import Foundation
import Metal
import QuartzCore
import os

/// Per-pass GPU timing, sampled on the GPU itself.
///
/// A capture in Instruments gives per-pass costs too, but only for the one
/// frame it caught, and the drift between two captures of this renderer is
/// around ten percent — enough to swallow anything worth measuring. Timestamps
/// written by the GPU at each pass boundary cost nothing per frame and can be
/// averaged over thousands, which is the difference between "bloom looks
/// expensive" and a number that survives being acted on. It was exactly that
/// difference here: a capture said bloom was 48% of the frame, and ablation
/// against these timestamps said 13%, with depth of field at 71%.
///
/// Off unless `PCB_GPU_TIMING` is set. Disabled it is four optional-chain
/// checks a frame and no object at all.
///
///     open --env PCB_GPU_TIMING=1 -a CircuitBoard
///     log stream --predicate 'subsystem == "com.pcb.render"' --style compact
final class GPUTimer: @unchecked Sendable {

    /// Ceiling on passes per frame: scene, temporal, two depth-of-field, three
    /// bloom, composite, and room to add one without thinking about it.
    private static let maxPasses = 12

    /// One buffer per frame in flight. The GPU is still writing last frame's
    /// while this frame encodes into the next, and resolving a buffer the GPU
    /// has not finished with returns `MTLCounterErrorValue`.
    private let buffers: [MTLCounterSampleBuffer]
    private var slot = 0

    /// Nanoseconds per GPU tick, calibrated against the wall clock.
    ///
    /// Deliberately not via `mach_timebase_info`: the CPU value
    /// `sampleTimestamps` returns is already in nanoseconds on this platform,
    /// not in mach ticks, so applying the timebase over-scales it by ~41x —
    /// which is what made the first version of this report a 647 ms frame.
    /// Timing against `CACurrentMediaTime` assumes nothing about either side's
    /// units.
    private let nsPerTick: Double

    /// Encoding state, touched only on the render thread.
    private var names: [String] = []

    private struct Stat { var n = 0; var total = 0.0; var lo = Double.infinity; var hi = 0.0 }
    private let table = OSAllocatedUnfairLock(initialState: [String: Stat]())
    private let order = OSAllocatedUnfairLock(initialState: [String]())
    private let frames = OSAllocatedUnfairLock(initialState: 0)

    private struct Totals { var sum = 0.0; var span = 0.0; var cmd = 0.0; var n = 0 }
    private let totals = OSAllocatedUnfairLock(initialState: Totals())

    init?(device: MTLDevice, framesInFlight: Int) {
        guard device.supportsCounterSampling(.atStageBoundary),
              let set = device.counterSets?.first(where: {
                  $0.name == MTLCommonCounterSet.timestamp.rawValue
              })
        else { return nil }

        var made: [MTLCounterSampleBuffer] = []
        for i in 0..<framesInFlight {
            let d = MTLCounterSampleBufferDescriptor()
            d.counterSet = set
            d.sampleCount = GPUTimer.maxPasses * 2
            d.storageMode = .shared
            d.label = "gpu timer \(i)"
            guard let b = try? device.makeCounterSampleBuffer(descriptor: d) else { return nil }
            made.append(b)
        }
        buffers = made

        let wall0 = CACurrentMediaTime()
        let (_, gpu0) = device.sampleTimestamps()
        Thread.sleep(forTimeInterval: 0.05)
        let (_, gpu1) = device.sampleTimestamps()
        let wall1 = CACurrentMediaTime()
        let ticks = Double(gpu1 &- gpu0)
        nsPerTick = ticks > 0 ? (wall1 - wall0) * 1e9 / ticks : 1
    }

    // MARK: - Encoding

    /// Render thread only.
    func beginFrame() {
        names.removeAll(keepingCapacity: true)
        slot = (slot + 1) % buffers.count
    }

    /// Attaches this pass's two timestamps to `descriptor`, under `name`.
    /// Silently does nothing past `maxPasses` — a missing row in the report is
    /// a better failure than a dropped frame.
    func attach(to descriptor: MTLRenderPassDescriptor, name: String) {
        let i = names.count
        guard i < GPUTimer.maxPasses else { return }
        names.append(name)
        guard let a = descriptor.sampleBufferAttachments[0] else { return }
        a.sampleBuffer = buffers[slot]
        a.startOfVertexSampleIndex = i * 2
        a.endOfVertexSampleIndex = MTLCounterDontSample
        a.startOfFragmentSampleIndex = MTLCounterDontSample
        a.endOfFragmentSampleIndex = i * 2 + 1
    }

    /// `MTLCounterSampleBuffer` is not `Sendable` — its contents are GPU-written
    /// and unsynchronised — but by the time a completion handler runs the GPU is
    /// done with this one, and nothing else touches it until its slot comes
    /// round again. Boxed so the assertion is named rather than waived wholesale.
    private struct SampleBox: @unchecked Sendable { let buffer: MTLCounterSampleBuffer }

    func endFrame(_ command: MTLCommandBuffer) {
        let box = SampleBox(buffer: buffers[slot])
        let passNames = names
        guard !passNames.isEmpty else { return }
        command.addCompletedHandler { [weak self] buffer in
            self?.resolve(box.buffer, passNames,
                          commandGpuNs: (buffer.gpuEndTime - buffer.gpuStartTime) * 1e9)
        }
    }

    private func resolve(_ buffer: MTLCounterSampleBuffer, _ passNames: [String],
                         commandGpuNs: Double) {
        let n = passNames.count
        guard let data = try? buffer.resolveCounterRange(0..<(n * 2)) else { return }
        var firstStart = MTLTimestamp.max, lastEnd = MTLTimestamp.min
        let seen: [(String, Double)] = data.withUnsafeBytes { raw in
            let ts = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            guard ts.count >= n * 2 else { return [] }
            var got: [(String, Double)] = []
            got.reserveCapacity(n)
            for i in 0..<n {
                let s = ts[i * 2].timestamp, e = ts[i * 2 + 1].timestamp
                // Written when a sample could not be taken — a culled pass, or a
                // buffer read before the GPU finished with it.
                guard s != MTLCounterErrorValue, e != MTLCounterErrorValue, e > s else { continue }
                firstStart = min(firstStart, s); lastEnd = max(lastEnd, e)
                got.append((passNames[i], Double(e &- s) * nsPerTick))
            }
            return got
        }
        guard !seen.isEmpty else { return }
        order.withLock { list in
            for (name, _) in seen where !list.contains(name) { list.append(name) }
        }
        table.withLock { t in
            for (name, ns) in seen {
                var st = t[name] ?? Stat()
                st.n += 1; st.total += ns
                st.lo = min(st.lo, ns); st.hi = max(st.hi, ns)
                t[name] = st
            }
        }
        frames.withLock { $0 += 1 }
        let span = lastEnd > firstStart ? Double(lastEnd &- firstStart) * nsPerTick : 0
        let sum = seen.reduce(0.0) { $0 + $1.1 }
        totals.withLock { t in t.sum += sum; t.span += span; t.cmd += commandGpuNs; t.n += 1 }
    }

    // MARK: - Reporting

    var frameCount: Int { frames.withLock { $0 } }

    /// One line per pass, in encode order.
    ///
    /// The number is **cumulative**, not the pass's own cost: on a tile-based
    /// GPU the [start-of-vertex, end-of-fragment] windows of consecutive passes
    /// overlap heavily, so each really reports "frame start to when this pass
    /// finished". Summing them gives five times the frame — which is why `sum`
    /// is printed next to `span` rather than on its own. The `delta` column is
    /// the difference from the previous pass and is a hint only: checked against
    /// ablation it was right for depth of field and five times too low for bloom.
    ///
    /// To price a stage, remove it — `PCB_SKIP=bloom`, `PCB_SKIP=dof` — and read
    /// `command buffer`. That is the number to trust.
    func report() -> String {
        let t = table.withLock { $0 }
        let names = order.withLock { $0 }
        var out = "GPU passes over \(frameCount) frames  (mean us, CUMULATIVE to end of pass)\n"
        var previous = 0.0
        for name in names {
            guard let s = t[name], s.n > 0 else { continue }
            let mean = s.total / Double(s.n)
            out += String(format: "  %-26s %8.1f us  (delta %+8.1f)  [min %7.1f  max %8.1f]  n=%d\n",
                          (name as NSString).utf8String!, mean / 1000,
                          (mean - previous) / 1000, s.lo / 1000, s.hi / 1000, s.n)
            previous = mean
        }
        let g = totals.withLock { $0 }
        if g.n > 0 {
            let k = Double(g.n)
            out += String(format: "  %-26s %8.1f us   (sum of passes - OVERLAPS, not the frame)\n",
                          ("sum" as NSString).utf8String!, g.sum / k / 1000)
            out += String(format: "  %-26s %8.1f us   (first pass start -> last pass end)\n",
                          ("span" as NSString).utf8String!, g.span / k / 1000)
            out += String(format: "  %-26s %8.1f us   (Metal gpuEndTime - gpuStartTime)  <- the frame\n",
                          ("command buffer" as NSString).utf8String!, g.cmd / k / 1000)
        }
        return out
    }

    func reset() {
        totals.withLock { $0 = Totals() }
        table.withLock { $0.removeAll() }
        order.withLock { $0.removeAll() }
        frames.withLock { $0 = 0 }
    }
}
