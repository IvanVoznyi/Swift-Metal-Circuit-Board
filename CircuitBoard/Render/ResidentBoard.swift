import Foundation
import Metal

/// One whole board: what it was generated from, the tiles that hold it and the
/// workers that fill them.
///
/// Changing the board used to empty the one ring there was, so "New board" or a
/// nudged slider blanked the picture and the tiles popped back in one a frame.
/// With everything a board owns in one object the renderer can hold two: the one
/// on screen goes on drawing and scrolling, untouched, until its replacement is
/// complete.
///
/// A ring is about 60 MB and a millisecond to allocate, so the second one exists
/// only from a change until the end of the dissolve.
final class ResidentBoard {

    /// Everything that decides what is in the tiles. Two boards with the same
    /// identity are the same picture.
    struct Identity: Equatable {
        /// Including the geometry, which the renderer derives from the drawable.
        var params: BoardParams
        var scale: Float
        var glow: Bool
        /// The flat and tilted views lay out different widths of board, so the
        /// view a board was laid out for is part of what it is.
        var tilted: Bool
    }

    private(set) var identity: Identity
    /// Grading that goes with this board: bloom is switched off along with the
    /// pad brightness, and the two must reach the screen together.
    var post: PostOptions
    let ring: TileRing
    private let store: TileStore

    /// When each parallax layer was first complete. The layers behind fade in as
    /// they land, so the first picture is not held up by depth nobody is looking
    /// at yet.
    var layerRevealedAt = [CFTimeInterval?](repeating: nil, count: Parallax.layers.count)

    /// Solved every frame by `solve`.
    private(set) var camera: Camera.Setup
    private(set) var front: ClosedRange<Int> = 0...0

    /// Reused every frame so the render thread does not allocate.
    private var wanted: [Int] = []
    private var visible: Set<Int> = []
    private var layerScratch: Set<Int> = []

    init(device: MTLDevice, identity: Identity, post: PostOptions) {
        self.identity = identity
        self.post = post
        ring = TileRing(device: device)
        store = TileStore(params: identity.params, ring: ring)
        camera = Camera.setup(aspect: 1, boardWidth: identity.params.geometry.width)
        wanted.reserveCapacity(64)
        store.update(identity.params, filler: ResidentBoard.filler(identity))
        store.beginBurst()
    }

    /// Start over as a different board. Only for one that is not on screen.
    func change(to new: Identity) {
        guard new != identity else { return }
        identity = new
        for i in layerRevealedAt.indices { layerRevealedAt[i] = nil }
        store.update(new.params, filler: ResidentBoard.filler(new))
    }

    private static func filler(_ id: Identity) -> TileFiller {
        TileFiller(geo: id.params.geometry, scale: id.scale,
                   teardrops: id.params.teardrops,
                   palette: id.params.palette, glow: id.glow)
    }

    /// Off the launch lane: there is a frame to protect from here on.
    func endBurst() { store.endBurst() }

    /// Flat view: the live board only. Without perspective there is no depth
    /// for the inner layers to sit in, so they would just stack three unrelated
    /// boards on top of one another.
    var layers: [Parallax.Layer] {
        identity.tilted ? Parallax.layers : [Parallax.foreground]
    }

    // MARK: - Every frame

    /// Where the camera is and which tiles it can see.
    func solve(scrollY: Double, pixelW: Int, pixelH: Int) {
        // Solved before residency, because how far down the strip is visible
        // falls out of the camera: a wider board is scaled up, so each tile
        // covers more ground and fewer of them fill the same depth.
        camera = Camera.setup(aspect: Float(pixelW) / Float(max(pixelH, 1)),
                              boardWidth: identity.params.geometry.width)

        // The tilted view runs the strip AWAY from the eye, so what is visible
        // extends to *lower* tile indices — the direction new board arrives
        // from — not forward the way the flat view scrolled. Getting this
        // backwards leaves the board a thin sliver at the bottom of the frame
        // with empty sky above it.
        if identity.tilted {
            let tile = Double(Board.tileHeight)
            let farthest = Int(((scrollY - camera.depthBoardUnits) / tile).rounded(.down))
            // A whole tile of slack here was a whole tile of board that is
            // never visible at any scroll position — generated, and drawn, for
            // nothing. Measured: world z 162…324 against a visible range of
            // −868…0. The only thing that actually reaches back past the near
            // edge is a seam trace overhanging its tile by a few units.
            let nearest = Int(((scrollY + Double(Board.seamOverhang)) / tile)
                              .rounded(.down))
            front = farthest...max(farthest, nearest)
        } else {
            front = TileLayout.visibleRange(scrollY: scrollY,
                                            heightPoints: Double(pixelH) / Double(identity.scale))
        }
    }

    /// Ask for the tiles this frame needs, and for the ones it will need soon.
    ///
    /// `filling` is a board that is not complete yet. The prefetch lead is left
    /// out for it — those tiles are for seconds from now, and starting them
    /// alongside the ones the reveal is waiting on only splits the machine
    /// between them.
    func request(filling: Bool) {
        // Enough slots for what THIS window needs, rather than one fixed number.
        //
        // A bigger window lays out a wider board, which scales the world down,
        // which means each tile covers less ground and more of them are needed
        // to reach the top of the frame. Fixed at 48 that ran out above about
        // 2045 points of width at 16:10 — "More Space" on a large laptop, or any
        // external 4K — and the symptom was the board *ending on screen*, with
        // the haze finishing partway up the picture and new tiles arriving in
        // plain sight at that edge.
        //
        // Sized from the camera instead, so a phone carries a phone's ring
        // (about 30 slots) and a 6K display gets what it actually needs. At
        // 1.45 MB a slot that is the difference between 43 MB and 93 MB.
        // Growing it re-allocates, which drops every resident tile — but the
        // only thing that changes it is a resize, and a resize makes a new
        // board anyway.
        let span = Int((camera.depthBoardUnits / Double(Board.tileHeight)).rounded(.up)) + 1
        let needed = min((span + Layout.prefetchAbove + Layout.prefetchBelow)
                         * Parallax.layers.count, Layout.maxCachedTiles)
        if ring.slotCount < needed { _ = ring.allocate(slots: needed) }

        // Each parallax layer draws a different stretch of the infinite board,
        // so every layer needs its own run of tiles resident — three disjoint
        // index ranges rather than one.
        wanted.removeAll(keepingCapacity: true)
        visible.removeAll(keepingCapacity: true)
        let lowest = front.lowerBound - (filling ? 0 : Layout.prefetchAbove)
        let highest = front.upperBound + (filling ? 0 : Layout.prefetchBelow)
        for layer in layers {
            for i in lowest...highest { wanted.append(i + layer.indexOffset) }
            for i in front { visible.insert(i + layer.indexOffset) }
        }
        // Nearest to the viewport first: that is what the eye reaches soonest.
        // Distance is measured *within* a layer — after subtracting its offset —
        // so a shifted layer is not treated as infinitely far away.
        wanted.sort { rank($0) < rank($1) }
        store.request(wanted, keeping: visible)
    }

    /// Every tile of every layer that is on screen this frame can be drawn.
    /// Valid after `request`.
    var isComplete: Bool { ring.allReady(visible) }

    /// The same, for one layer.
    func isComplete(_ layer: Parallax.Layer) -> Bool {
        layerScratch.removeAll(keepingCapacity: true)
        for i in front { layerScratch.insert(i + layer.indexOffset) }
        return ring.allReady(layerScratch)
    }

    /// How urgent a tile is, in tiles from the viewport.
    ///
    /// Each parallax layer draws a different stretch of the board, shifted by
    /// its `indexOffset`, so raw index distance is meaningless across layers —
    /// a background tile would always score as six hundred thousand away. The
    /// offset is subtracted first, and the best (nearest) layer wins.
    private func rank(_ index: Int) -> Int {
        let centre = (front.lowerBound + front.upperBound) / 2
        var best = Int.max
        for layer in Parallax.layers {
            best = min(best, abs(index - layer.indexOffset - centre))
        }
        return best
    }

    /// Expands newly arrived tiles into capsule instances. One small dispatch
    /// per tile, on its own queue and outside the frame's command buffer.
    /// `filling` lifts the pacing: a board nobody can see yet has no arrivals to
    /// spread out, only a wait to shorten.
    func expandArrivals(filling: Bool, pass: BoardPass, queue: MTLCommandQueue,
                        stats: FrameStats) {
        let budget = filling ? Layout.burstExpansionsPerFrame : Layout.expansionsPerFrame
        var done = 0
        while done < budget,
              let command = queue.makeCommandBuffer(),
              let next = ring.nextToExpand(rank: { rank($0) }) {
            let slot = next.slot, epoch = next.epoch
            command.label = "expand tile \(next.index)"
            pass.encodeExpansion(slot: slot, ring: ring, in: command)
            // The ring, not `self`: this runs on whatever thread Metal finishes
            // on, and the ring is the only thing it needs.
            command.addCompletedHandler { [ring, weak stats] buffer in
                stats?.recordBakeGpu(buffer.gpuEndTime - buffer.gpuStartTime)
                ring.markReady(slot, epoch: epoch)
            }
            command.commit()
            done += 1
        }
    }
}
