import Foundation
import os
import MetalKit
import QuartzCore
import simd

/// Drives the viewport: advances the drift, keeps the right tiles resident, and
/// draws them.
///
/// The board drifts downward forever — position decreases without bound, so
/// freshly generated tiles arrive at the top. Tile indices go negative
/// indefinitely and the seam hash is defined over signed indices, so copper
/// still crosses every boundary.
///
/// Tiles are drawn straight to the drawable as vector instances. There is no
/// intermediate texture, which means no bake to schedule, no slice residency to
/// juggle, and no resample between the board and the screen — the scroll offset
/// is an exact position. Per-frame GPU work is proportional to visible
/// complexity, but it is the *same* every frame, and constancy is what
/// smoothness actually needs.
final class Renderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let frameQueue: MTLCommandQueue
    private let setupQueue: MTLCommandQueue
    private let pass: BoardPass
    private let post: PostPass
    let stats: FrameStats

    // ── Boards ──────────────────────────────────────────────────────────────
    // At most two at once. A change builds `pending` out of sight while
    // `current` goes on drawing; when it is complete it becomes `current` and
    // the old one becomes `outgoing` for the length of the dissolve.
    private var current: ResidentBoard?
    private var pending: ResidentBoard?
    private var outgoing: ResidentBoard?
    private var swappedAt: CFTimeInterval = 0

    /// What the UI last asked for. The geometry in it is not used; that comes
    /// from the drawable.
    private var params: BoardParams
    private var options = RenderOptions()
    /// Started only once the whole strip is resident — see `revealedAt`.
    private var clock: ScrollClock
    /// When the *live* board first became complete. Until then nothing moves
    /// and no clock has started: the board arrives whole instead of being
    /// watched to assemble itself out of the distance.
    private var revealedAt: CFTimeInterval?
    private var frameClock: FrameClock
    /// Filled in by the drawable's presented handler; drained once a frame.
    private let presentation = PresentationClock()
    private var scale: Float = 1
    /// Where the board was last frame, so the temporal pass knows how far it
    /// slid. The whole of the scene's motion — nothing else moves.
    private var lastScrollY: Double = 0
    private let refreshInterval: Double

    /// Keeps the CPU from running more than a couple of frames ahead of the
    /// GPU, so a stall shows up as a stall rather than as unbounded latency.
    private let inFlight = DispatchSemaphore(value: 3)
    private var gpuTimer: GPUTimer?
    private var lastTimerReport = 0.0

    /// The app is sandboxed, so it cannot write a report to an arbitrary path,
    /// and under Launch Services it has no stdout to print to. The unified log
    /// is reachable from both. One line per call — a multi-line message gets
    /// truncated.
    private static let timingLog = Logger(subsystem: "com.pcb.render", category: "gputiming")

    private func emitTiming(_ text: String) {
        for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
            Renderer.timingLog.notice("\(line, privacy: .public)")
        }
    }

    /// Reused every frame so the render thread does not allocate.
    private var readyScratch: [(index: Int, slot: Int)] = []

    /// Main actor because it configures the `MTKView`, which is main-actor
    /// isolated. The delegate methods already are, through the protocol; only
    /// the initialiser had to be said out loud. It is built from SwiftUI's
    /// view-making, which is on the main actor anyway, so this costs a
    /// declaration and no hops.
    @MainActor
    init?(view: MTKView, params: BoardParams, stats: FrameStats) {
        guard let device = view.device ?? MTLCreateSystemDefaultDevice(),
              let frameQueue = device.makeCommandQueue(),
              let setupQueue = device.makeCommandQueue(),
              let pass = BoardPass(device: device, colorFormat: PostPass.hdrFormat),
              let post = PostPass(device: device, drawableFormat: view.colorPixelFormat)
        else { return nil }
        self.device = device
        self.frameQueue = frameQueue
        self.setupQueue = setupQueue
        self.pass = pass
        self.post = post
        self.params = params
        self.stats = stats
        clock = ScrollClock(now: CACurrentMediaTime())
        frameClock = FrameClock(refreshRate: view.preferredFramesPerSecond)
        refreshInterval = 1.0 / Double(max(view.preferredFramesPerSecond, 1))
        if ProcessInfo.processInfo.environment["PCB_GPU_TIMING"] != nil {
            gpuTimer = GPUTimer(device: device, framesInFlight: 3)
            post.timer = gpuTimer
            let state = gpuTimer == nil ? "UNSUPPORTED" : "on"
            Renderer.timingLog.notice("gpu timing: \(state, privacy: .public)")
        }
        readyScratch.reserveCapacity(Layout.maxCachedTiles)

        view.framebufferOnly = true
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        let substrate = params.palette.substrate
        view.clearColor = MTLClearColor(red: Double(substrate.x),
                                        green: Double(substrate.y),
                                        blue: Double(substrate.z), alpha: 1)
        super.init()
        stats.setRefreshRate(view.preferredFramesPerSecond)
    }

    /// Takes the sliders from the UI. Only noted here: `reconcile` compares it
    /// with the boards there are once a frame, so however many changes arrive in
    /// between, one board is built for the last of them.
    func apply(_ ui: BoardParams) { params = ui }

    /// Settings that reach the screen without touching a tile — except glow and
    /// the tilt, which are part of a board's identity and so go through
    /// `reconcile` like any other change.
    func apply(_ new: RenderOptions) { options = new }

    /// Bring the boards into line with what is wanted.
    private func reconcile(_ wanted: ResidentBoard.Identity) {
        guard let current else {
            current = ResidentBoard(device: device, identity: wanted, post: options.post)
            return
        }
        // Nothing on screen yet, so nothing to preserve.
        if revealedAt == nil { current.change(to: wanted); current.post = options.post; return }
        if current.identity == wanted {
            pending = nil                    // changed back before it was ready
            current.post = options.post
        } else if let pending {
            pending.change(to: wanted)
            pending.post = options.post
        } else if outgoing == nil {
            pending = ResidentBoard(device: device, identity: wanted, post: options.post)
        }
        // Otherwise a dissolve is still running. It is over in a moment, and
        // waiting for it is what keeps this to two boards rather than three.
    }

    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        inFlight.wait()
        guard let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor else {
            inFlight.signal()
            return
        }

        let pixelW = Int(view.drawableSize.width)
        let pixelH = Int(view.drawableSize.height)
        guard pixelW > 0, pixelH > 0 else {
            inFlight.signal()
            return
        }

        // Backing scale, derived from the drawable rather than the screen so a
        // resized window and a retina display are the same code path.
        let newScale = Float(view.drawableSize.width / max(view.bounds.width, 1))
        if newScale != scale { scale = newScale }
        // The tilted board is laid out wider than the window so that magnifying
        // it to cover the far end of the strip does not also magnify the
        // copper. The flat view maps board units to points, so it takes the
        // window width unchanged.
        let widthScale = options.tilted ? Board.tiltedWidthScale : 1
        var wantedParams = params
        wantedParams.geometry = BoardGeometry(width: Float(pixelW) / scale * widthScale)
        reconcile(ResidentBoard.Identity(params: wantedParams, scale: scale,
                                         glow: options.glow, tilted: options.tilted))

        // ── Where the board is ──────────────────────────────────────────────
        // What the display did with the last frame, before deciding where the
        // board is for this one.
        frameClock.observePresented(presentation.latest)
        let now = frameClock.tick(now: CACurrentMediaTime())
        // Nothing has moved yet if the strip is still filling in — the drift
        // starts from the moment the board is whole.
        let scrollY = revealedAt == nil ? 0 : clock.position(at: now)

        // ── Residency ───────────────────────────────────────────────────────
        if let outgoing {
            if now - swappedAt >= Anim.boardDissolve {
                self.outgoing = nil
                post.releaseOutgoing()
            } else {
                // Drawn, not fed: its prefetch lead outlasts the dissolve.
                outgoing.solve(scrollY: scrollY, pixelW: pixelW, pixelH: pixelH)
            }
        }
        for board in [current, pending] {
            guard let board else { continue }
            let filling = board === pending || revealedAt == nil
            board.solve(scrollY: scrollY, pixelW: pixelW, pixelH: pixelH)
            board.request(filling: filling)
            board.expandArrivals(filling: filling, pass: pass, queue: setupQueue, stats: stats)
        }

        // ── The swap ────────────────────────────────────────────────────────
        // Only once every layer is whole. The scroll and every clock carry
        // straight on: it is the board that changes, not where we are on it.
        if let next = pending, next.isComplete {
            for i in next.layerRevealedAt.indices { next.layerRevealedAt[i] = -.infinity }
            next.endBurst()
            outgoing = current
            current = next
            pending = nil
            swappedAt = now
        }
        guard let current else { inFlight.signal(); return }

        // ── The first reveal ────────────────────────────────────────────────
        // Per layer, and the live board goes first. The board still arrives
        // whole — no layer is ever seen half-built — but the depth behind it
        // fades in as it lands rather than holding up the picture. Latched: a
        // gap opening later is a dropped tile for the prefetch to catch, not a
        // reason to hide the board and start over.
        for (i, layer) in current.layers.enumerated() where current.layerRevealedAt[i] == nil {
            guard current.isComplete(layer) else { continue }
            current.layerRevealedAt[i] = now
            guard layer.drawsDetail else { continue }
            // The live board is what the drift and every clock are timed from.
            revealedAt = now
            clock = ScrollClock(now: now)
            current.endBurst()
        }

        // Just the clock. Where each trace's head is depends on that trace's own
        // phase, period and speed, which only the fragment shader can resolve.
        let pulseTime = Float(revealedAt.map { now - $0 } ?? 0)

        // ── Draw ────────────────────────────────────────────────────────────
        post.resize(width: pixelW, height: pixelH)

        guard let command = frameQueue.makeCommandBuffer() else { inFlight.signal(); return }
        gpuTimer?.beginFrame()
        command.addCompletedHandler { [inFlight] _ in inFlight.signal() }
        var outgoingWeight: Float = 0
        if let outgoing, let enc = post.beginOutgoingScene(in: command) {
            outgoingWeight = Anim.outgoingWeight(swappedAt: swappedAt, now: now)
            _ = encode(outgoing, scrollY: scrollY, now: now, pulseTime: pulseTime,
                       pixelW: pixelW, pixelH: pixelH, in: enc)
            enc.endEncoding()
        }
        guard let enc = post.beginScene(in: command) else {
            // Commit it empty: the handler above is what gives the frame's
            // semaphore back, and it never runs on a buffer that is dropped.
            command.commit()
            return
        }
        let drawn = encode(current, scrollY: scrollY, now: now, pulseTime: pulseTime,
                           pixelW: pixelW, pixelH: pixelH, in: enc)
        if outgoingWeight > 0 { post.drawOutgoing(weight: outgoingWeight, in: enc) }
        enc.endEncoding()

        // The depth of field is a screen-space pass, and everything it needs to
        // know about depth is the two ends of the strip.
        //
        // Bloom and blur cross over with the boards: switching glow or the tilt
        // changes both, and they would otherwise jump ahead of the picture.
        var postOptions = current.post
        if let outgoing, outgoingWeight > 0 {
            postOptions.bloomIntensity += (outgoing.post.bloomIntensity
                                           - postOptions.bloomIntensity) * outgoingWeight
        }
        let tilted = current.identity.tilted
        let outgoingTilted = outgoingWeight > 0 ? outgoing?.identity.tilted ?? tilted : tilted
        if tilted || outgoingTilted, let camera = tilted ? current.camera : outgoing?.camera {
            postOptions.dofStrength = tilted == outgoingTilted ? 1
                : (tilted ? 1 - outgoingWeight : outgoingWeight)
            postOptions.invNear = camera.invNear
            postOptions.invFar = camera.invFar
            postOptions.focusDistance = camera.focusDistance
        }
        // ── Temporal accumulation ───────────────────────────────────────────
        // The board is a plane and the camera never moves, so the only thing
        // that changed between frames is how far the strip has slid — which is
        // the whole motion vector field, in one number. See `temporalAccumulate`.
        var temporalFrame: TemporalFrame?
        // Not while the view itself is changing: half the picture is flat then,
        // and does not move the way the reprojection assumes.
        if tilted, outgoingTilted, revealedAt != nil {
            let camera = current.camera
            var view = PCBViewUniforms()
            view.viewProj = camera.viewProj
            view.camX = camera.eye.x
            view.camY = camera.eye.y
            view.camZ = camera.eye.z
            let delta = Float(scrollY - lastScrollY) * camera.worldScale
            temporalFrame = TemporalFrame(
                view: view,
                invViewProj: camera.viewProj.inverse,
                boardDelta: delta)
        }
        lastScrollY = scrollY

        post.finish(into: rpd, options: postOptions, temporal: temporalFrame,
                    in: command)

        stats.beginFrame(at: CACurrentMediaTime(), readyTiles: drawn)
        command.addCompletedHandler { [weak stats] buffer in
            stats?.recordFrameGpu(buffer.gpuEndTime - buffer.gpuStartTime)
        }
        if let gpuTimer {
            gpuTimer.endFrame(command)
            let now = CACurrentMediaTime()
            if lastTimerReport == 0 { lastTimerReport = now }
            // Discard the first stretch: the board is still arriving and the
            // burst lane is loaded, so the passes are not doing steady work.
            else if now - lastTimerReport > 5, gpuTimer.frameCount > 120 {
                emitTiming(gpuTimer.report())
                gpuTimer.reset()
                lastTimerReport = now
            }
        }
        #if os(macOS)
        // When this frame actually reaches the screen, which is what the board's
        // motion is paced from — see `FrameClock`.
        //
        // macOS only, and not by choice: `addPresentedHandler` and
        // `presentedTime` are macOS/Mac Catalyst, with no iOS counterpart on
        // `MTLDrawable`. iOS would want `CADisplayLink.targetTimestamp`, which
        // `MTKView` owns privately and does not hand out. Without a reference,
        // `FrameClock` falls back to pacing off the draw call — the behaviour
        // both platforms had before this — so the phone is no worse than it was,
        // just not yet better.
        drawable.addPresentedHandler { [presentation] presented in
            presentation.record(presented.presentedTime)
        }

        // Pin the presentation cadence so a ProMotion panel holds its rate
        // instead of drifting down when the app is this cheap to draw.
        command.present(drawable, afterMinimumDuration: refreshInterval)
        #else
        command.present(drawable)
        #endif
        command.commit()
    }

    /// Draws one board into an open scene pass. Returns how many tiles of the
    /// deepest layer went in, for the readout.
    private func encode(_ board: ResidentBoard, scrollY: Double, now: CFTimeInterval,
                        pulseTime: Float, pixelW: Int, pixelH: Int,
                        in enc: MTLRenderCommandEncoder) -> Int {
        let ring = board.ring, camera = board.camera, front = board.front
        let tilted = board.identity.tilted, palette = board.identity.params.palette
        let scale = board.identity.scale
        var drawn = 0

        // The board sits on the XZ plane. Under the tilted camera the scroll
        // carries it toward the eye; the flat projection is the same board seen
        // straight down, which is what the tests measure against.
        let viewProj = tilted
            ? camera.viewProj
            : Camera.orthographic(pixelWidth: Float(pixelW),
                                  pixelHeight: Float(pixelH), scale: scale)

        for (layerIndex, layer) in board.layers.enumerated() {
            let shift = layer.indexOffset
            let layerRange = (front.lowerBound + shift)...(front.upperBound + shift)
            ring.collectReady(in: layerRange, into: &readyScratch)

            // Drop tiles the haze has already finished with.
            //
            // The farthest drawn tile sits *entirely* beyond `fogEnd` by design
            // — that is what stops a tile popping into view when it arrives
            // (see `Camera.hazedDepth`). Every one of its fragments is shaded
            // and then multiplied by a fog of zero, once per layer, every frame.
            //
            // A tile's nearest edge is its far board edge carried by the scroll;
            // if even that is past where the haze completes, nothing it draws
            // can reach the screen. Conservative on purpose: the parallax layers
            // sit a little above and below the plane this measures, so the test
            // has to be one that cannot cull something still faintly visible.
            if tilted {
                readyScratch.removeAll {
                    Camera.isFullyHazed(place: $0.index - layer.indexOffset,
                                        scrollY: scrollY, setup: camera)
                }
            }
            guard !readyScratch.isEmpty else { continue }
            drawn = max(drawn, readyScratch.count)

            var uniforms = PCBViewUniforms()
            uniforms.viewProj = viewProj
            uniforms.viewHalfW = Float(pixelW) * 0.5
            uniforms.viewHalfH = Float(pixelH) * 0.5
            // The tilted camera looks down the middle of the strip, so the
            // board is centred on it. The flat view maps board x straight to
            // pixels and must not be shifted.
            uniforms.originX = tilted
                ? layer.offsetX - board.identity.params.geometry.width / 2
                : layer.offsetX
            uniforms.height = tilted ? layer.height : 0
            uniforms.fade = layer.fade
            uniforms.subR = palette.substrate.x
            uniforms.subG = palette.substrate.y
            uniforms.subB = palette.substrate.z
            uniforms.worldScale = tilted ? camera.worldScale : 1
            uniforms.camX = camera.eye.x
            uniforms.camY = camera.eye.y
            uniforms.camZ = camera.eye.z
            // Depth of field only makes sense once there is depth.
            uniforms.focusDist = camera.focusDistance
            uniforms.cocScale = tilted ? Camera.cocScale : 0
            uniforms.cocMax = Camera.cocMax
            uniforms.fogStart = tilted ? camera.fogStart : 0
            uniforms.fogEnd = tilted ? camera.fogEnd : 0
            // Each layer fades up from its own moment, so the live board is not
            // held back by the depth behind it.
            uniforms.alpha = Anim.introAlpha(revealedAt: board.layerRevealedAt[layerIndex],
                                             now: now)
            uniforms.pulseTime = pulseTime
            uniforms.runR = palette.runner.x
            uniforms.runG = palette.runner.y
            uniforms.runB = palette.runner.z
            uniforms.runMix = palette.runner.w
            uniforms.pulseGain = layer.pulses ? Pulse.gain : 0

            // The *inner* layers lay their substrate down opaque before their
            // copper, so each is a solid board rather than a floating mesh of
            // wires and the stack reads as a stack.
            //
            // The live board does not, and that is the whole point: it is the
            // one you look through. Slabbing it too hid every layer behind it,
            // since it spans the full width and the offsets between layers are
            // small next to that — three boards, only one of them visible.
            //
            // Tilted only. Flat, the layers are coplanar and a slab would
            // simply cover the board.
            if tilted && !layer.drawsDetail {
                pass.begin(.solids, halo: palette.traceHalo, enc)
                for (index, _) in readyScratch {
                    let place = index - layer.indexOffset
                    uniforms.originZ = Float(Double(place) * Double(Board.tileHeight)
                                             - scrollY) + layer.offsetZ
                    pass.drawSubstrate(width: board.identity.params.geometry.width,
                                       colour: palette.substrate * layer.substrateDim,
                                       view: &uniforms, in: enc)
                }
            }

            // Stage-major across tiles: a seam trace overhangs its own tile by
            // a few units, so drawing a whole tile at a time would let one
            // tile's halo darken its neighbour's copper.
            for stage in BoardPass.Stage.allCases {
                // A deep layer draws copper only — silkscreen and package
                // bodies at 20% fade are noise. Its pads are optional, and
                // switching them on is a draw-call decision, not a rebuild.
                let padsOnly = !layer.drawsDetail && stage == .solids
                if !layer.drawsDetail {
                    if stage == .glyphs { continue }
                    if padsOnly && !options.backgroundPads { continue }
                }
                pass.begin(stage, halo: palette.traceHalo, enc)
                for (index, slot) in readyScratch {
                    // Board y = 0 of this tile, in world Z: its place in the
                    // strip, carried by the scroll. The layer's index offset
                    // only selects *which* circuitry to draw, so it is taken
                    // back out here — otherwise the layer would sit hundreds of
                    // thousands of tiles away.
                    let place = index - layer.indexOffset
                    uniforms.originZ = Float(Double(place) * Double(Board.tileHeight)
                                             - scrollY) + layer.offsetZ
                    if padsOnly {
                        pass.drawPads(slot: slot, ring: ring, view: &uniforms, in: enc)
                    } else {
                        pass.draw(stage, slot: slot, ring: ring, view: &uniforms, in: enc)
                    }
                }
            }
        }
        return drawn
    }
}
