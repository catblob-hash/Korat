import QuartzCore
import UIKit
import os

/// The canvas: a layer the core draws the workflow into, and the fingers on it.
///
/// One finger moves the view, two zoom it. A tap picks what is there, a finger that rests picks it up. While several things are being chosen one finger
/// draws a box around them, and two move the view. A frame is drawn only when the core says one is due: at rest nothing runs.
final class CanvasView: UIView, @MainActor CAMetalDisplayLinkDelegate {
    static let shared = CanvasView()

    override class var layerClass: AnyClass { CAMetalLayer.self }

    /// What a touch came to: the screen around the canvas answers it.
    var told: (Told) -> Void = { _ in }

    enum Told {
        /// A tap on something (its answer).
        case tapped(J)
        /// Something was held and let go of where it was, or the ground was.
        case menu(J, CGPoint)
        /// A wire was let go of over the ground: a node is to be made there.
        case newNode
        /// The view was moved by hand.
        case moved
    }

    /// Several things are being chosen.
    var many = false { didSet { pan.minimumNumberOfTouches = 1 } }

    /// (it hands over the picture to draw into: asking the layer for one waits for the screen, on this thread)
    private var link: CAMetalDisplayLink?
    /// When the refresh drawn last is shown.
    private var shown = 0.0
    private var attached = false
    private var later: DispatchWorkItem?
    private var size = CGSize.zero

    private let pan = UIPanGestureRecognizer()
    private let pinch = UIPinchGestureRecognizer()
    private let tap = UITapGestureRecognizer()
    private let double = UITapGestureRecognizer()
    private let hold = UILongPressGestureRecognizer()

    private init() {
        super.init(frame: .zero)
        isMultipleTouchEnabled = true
        backgroundColor = UIColor(P.ground)
        layer.isOpaque = true
        isAccessibilityElement = false
        accessibilityIdentifier = "canvas"
        for (g, what) in [(pan, #selector(panned)), (pinch, #selector(pinched)), (tap, #selector(tapped)), (double, #selector(doubled)), (hold, #selector(held))] as [(UIGestureRecognizer, Selector)] {
            g.addTarget(self, action: what)
            // (no touch is held back for a second tap that may come: nothing here waits for one, and UIKit 27 falls over what it held back)
            (g.delaysTouchesBegan, g.delaysTouchesEnded) = (false, false)
            g.delegate = self
            addGestureRecognizer(g)
        }
        pan.maximumNumberOfTouches = 2
        pan.allowedScrollTypesMask = .all
        double.numberOfTapsRequired = 2
        // (a finger that rests this long means the thing under it: a view being moved has long begun to move)
        hold.minimumPressDuration = 0.26
        hold.allowableMovement = 8
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (view: CanvasView, _: UITraitCollection) in
            Core.shared.act("dark", ["on": view.traitCollection.userInterfaceStyle != .light])
        }
    }

    required init?(coder: NSCoder) { fatalError() }

    #if DEBUG
    /// Frames, their seconds, the longest.
    var counted = (0, 0.0, 0.0)
    /// When each frame was begun, and when it was on the screen.
    nonisolated static let seen = OSAllocatedUnfairLock(initialState: [(Double, Double)]())
    #endif

    // MARK: drawing

    override func layoutSubviews() {
        super.layoutSubviews()
        guard let screen = window?.screen, bounds.width > 1, bounds.height > 1 else { return }
        let scale = screen.nativeScale
        contentScaleFactor = scale
        let px = CGSize(width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded())
        if !attached {
            attached = korat_attach(Unmanaged.passUnretained(layer).toOpaque(), UInt32(px.width), UInt32(px.height), Float(scale))
            size = px
        } else if size != px {
            size = px
            (layer as? CAMetalLayer)?.drawableSize = px
            korat_resize(UInt32(px.width), UInt32(px.height), Float(scale))
        }
        follow()
        wake()
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window == nil {
            link?.invalidate()
            link = nil
            stopMoving()
        } else { follow() }
    }

    /// Follows the screen, from when there is something on it to draw into.
    private func follow() {
        guard link == nil, attached, window != nil, let layer = layer as? CAMetalLayer else { return }
        let l = CAMetalDisplayLink(metalLayer: layer)
        l.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
        l.delegate = self
        l.add(to: .main, forMode: .common)
        link = l
    }

    /// Something changed: a frame may be due.
    func wake() { link?.isPaused = false }

    func metalDisplayLink(_ l: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        // (after a rest the time since the last one is not what the view moved for)
        let dt = update.targetPresentationTimestamp - shown
        shown = update.targetPresentationTimestamp
        move(dt > 0 && dt < 0.05 ? dt : 1.0 / 120)
        let began = CACurrentMediaTime()
        #if DEBUG && !targetEnvironment(simulator)
        update.drawable.addPresentedHandler { @Sendable d in
            let at = d.presentedTime
            if at > 0 { Self.seen.withLock { $0.append((began, at)) } }
        }
        #endif
        let next = korat_frame(Unmanaged.passUnretained(update.drawable).toOpaque())
        #if DEBUG
        let took = CACurrentMediaTime() - began
        counted = (counted.0 + 1, counted.1 + took, max(counted.2, took))
        #endif
        guard next != 0, moving == nil else { return }
        l.isPaused = true
        later?.cancel()
        if next > 0 {
            let again = DispatchWorkItem { [weak self] in self?.wake() }
            later = again
            DispatchQueue.main.asyncAfter(deadline: .now() + next, execute: again)
        }
    }

    // MARK: the view moving by itself

    private enum Moving {
        /// Thrown: points a second.
        case thrown(CGVector)
        /// On its way from one place to another.
        case to(from: Place, to: Place, at: Double, over: Double)
        /// Something held at an edge pulls the view along.
        case edge(CGVector)
    }

    struct Place {
        var x: CGFloat, y: CGFloat, zoom: CGFloat
    }

    private var moving: Moving?

    var place: Place {
        var (x, y, z) = (Float(0), Float(0), Float(1))
        korat_view(&x, &y, &z)
        return Place(x: CGFloat(x), y: CGFloat(y), zoom: CGFloat(z))
    }

    private func move(_ dt: Double) {
        switch moving {
        case .thrown(let v):
            korat_pan(Float(v.dx * dt), Float(v.dy * dt))
            // (as a scroll view slows down)
            let k = pow(0.998, dt * 1000)
            let next = CGVector(dx: v.dx * k, dy: v.dy * k)
            if hypot(next.dx, next.dy) < 12 { settle() } else { moving = .thrown(next) }
        case .to(let a, let b, let at, let over):
            let now = at + dt
            let t = min(now / over, 1)
            let e = 1 - pow(1 - t, 3)
            // (about the middle of what is seen, the zoom by its logarithm: nothing swings on the way)
            let mid = CGPoint(x: bounds.midX, y: bounds.midY)
            let z = exp(log(a.zoom) + (log(b.zoom) - log(a.zoom)) * e)
            let ca = CGPoint(x: (mid.x - a.x) / a.zoom, y: (mid.y - a.y) / a.zoom), cb = CGPoint(x: (mid.x - b.x) / b.zoom, y: (mid.y - b.y) / b.zoom)
            let c = CGPoint(x: ca.x + (cb.x - ca.x) * e, y: ca.y + (cb.y - ca.y) * e)
            korat_look(Float(mid.x - c.x * z), Float(mid.y - c.y * z), Float(z))
            moving = t < 1 ? .to(from: a, to: b, at: now, over: over) : nil
            if t >= 1 {
                korat_look(Float(b.x), Float(b.y), Float(b.zoom))
                settle()
            }
        case .edge(let v):
            korat_pan(Float(v.dx * dt), Float(v.dy * dt))
        case nil: break
        }
    }

    private func stopMoving() { moving = nil }

    /// The view came to rest: it is kept, and a zoom past its ends goes back.
    private func settle() {
        moving = nil
        if let z = Core.shared.ask("settle").number {
            let p = place
            let mid = CGPoint(x: bounds.midX, y: bounds.midY)
            let k = z / p.zoom
            go(Place(x: mid.x - (mid.x - p.x) * k, y: mid.y - (mid.y - p.y) * k, zoom: z), over: 0.2)
        }
    }

    /// Takes the view somewhere.
    func go(_ to: Place, over: Double = 0.38) {
        if UIAccessibility.isReduceMotionEnabled {
            korat_look(Float(to.x), Float(to.y), Float(to.zoom))
            settle()
        } else {
            moving = .to(from: place, to: to, at: 0, over: over)
        }
        wake()
    }

    func go(_ to: J, over: Double = 0.38) {
        guard to.zoom.exists else { return }
        go(Place(x: to.x.number ?? 0, y: to.y.number ?? 0, zoom: to.zoom.number ?? 1), over: over)
    }

    /// Workflows whose view was seen to since the app began.
    private var met: Set<UInt64> = []

    /// A workflow comes up. One nobody has moved about in here (a new one, one laid out for a wide window) shows all of itself; another is as it was left.
    /// (It comes up empty where its nodes are only told by the backend, a moment later.)
    func comesUp() {
        let core = Core.shared, tab = core.tabs.on.u64
        guard tab != 0, !core.canvas.fresh.yes, !core.canvas.empty.yes, bounds.width > 1, met.insert(tab).inserted else { return }
        let p = place
        // (where the core puts a workflow no hand has moved: the one it begins with a little lower)
        guard abs(p.x - 40) < 0.01, [40, 60].contains(where: { abs(p.y - $0) < 0.01 }), abs(p.zoom - 1) < 0.001 else { return }
        let to = Core.shared.ask("whole")
        guard let z = to.zoom.number else { return }
        moving = nil
        korat_look(Float(to.x.number ?? 0), Float(to.y.number ?? 0), Float(z))
        settle()
        wake()
    }

    /// Something is put into the workflow by hand: the view is the user's.
    func isMet() { met.insert(Core.shared.tabs.on.u64) }

    /// All of the workflow in sight.
    func showAll() { go(Core.shared.ask("whole")) }

    /// Moves as little as brings a thing into sight.
    func bringIn(_ id: UInt64) {
        let by = Core.shared.ask("sight", ["id": id])
        guard by.exists else { return }
        let p = place
        go(Place(x: p.x + (by.x.number ?? 0), y: p.y + (by.y.number ?? 0), zoom: p.zoom), over: 0.3)
    }

    // MARK: fingers

    private var boxed = false

    private func xy(_ p: CGPoint) -> [String: Any] { ["x": p.x, "y": p.y] }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        super.touchesBegan(touches, with: event)
        // (a finger stops a view that was thrown)
        if case .thrown = moving { settle() }
    }

    @objc private func panned(_ g: UIPanGestureRecognizer) {
        let at = g.location(in: self)
        switch g.state {
        case .began:
            stopMoving()
            boxed = many && g.numberOfTouches == 1
            if boxed {
                let by = g.translation(in: self)
                Core.shared.ask("box", xy(CGPoint(x: at.x - by.x, y: at.y - by.y)))
            }
            told(.moved)
        case .changed:
            if boxed {
                // (a second finger: the view was meant)
                if g.numberOfTouches > 1 {
                    Core.shared.act("forget")
                    boxed = false
                } else {
                    _ = korat_pull(Float(at.x), Float(at.y))
                }
            } else {
                let by = g.translation(in: self)
                korat_pan(Float(by.x), Float(by.y))
            }
            g.setTranslation(.zero, in: self)
            wake()
        case .ended, .cancelled, .failed:
            if boxed {
                Core.shared.act("let_go", xy(at))
                boxed = false
            } else {
                let v = g.velocity(in: self)
                if g.state == .ended, hypot(v.x, v.y) > 90, pinch.state != .changed {
                    moving = .thrown(CGVector(dx: v.x, dy: v.y))
                } else if pinch.state != .changed {
                    settle()
                }
            }
            wake()
        default: break
        }
    }

    @objc private func pinched(_ g: UIPinchGestureRecognizer) {
        switch g.state {
        case .began:
            stopMoving()
            told(.moved)
        case .changed:
            let at = g.location(in: self)
            korat_zoom(Float(g.scale), Float(at.x), Float(at.y))
            g.scale = 1
            wake()
        case .ended, .cancelled, .failed: settle()
        default: break
        }
    }

    @objc private func tapped(_ g: UITapGestureRecognizer) {
        var with = xy(g.location(in: self))
        with["many"] = many
        let what = Core.shared.act("tap", with)
        if what.on.string == "slot" || what.ok.yes { Touch.ticked() }
        told(.tapped(what))
    }

    /// (The first tap has done what one does: a second right after it opens a subgraph, or takes the view near and back.)
    @objc private func doubled(_ g: UITapGestureRecognizer) {
        guard !many else { return }
        let at = g.location(in: self)
        let what = Core.shared.act("double", xy(at))
        guard what.on.string == "ground" else {
            if what.on.string == "opened" { showAll() }
            return
        }
        // (from afar near, to where the finger is; near, all of it; and all of it, if that is near already, nearer)
        let p = place, all = Core.shared.ask("whole").zoom.number ?? 1
        let same = abs(p.zoom / all - 1) < 0.06
        guard p.zoom < 0.8 || same else { return showAll() }
        let k = (p.zoom < 0.8 ? 1 : p.zoom * 1.7) / p.zoom
        go(Place(x: at.x - (at.x - p.x) * k, y: at.y - (at.y - p.y) * k, zoom: p.zoom * k), over: 0.3)
    }

    private var pulls = false
    private var snapped = false

    @objc private func held(_ g: UILongPressGestureRecognizer) {
        let at = g.location(in: self)
        switch g.state {
        case .began:
            stopMoving()
            let what = Core.shared.act("hold", xy(at))
            pulls = what.on.string != "ground" && what.on.string != "io"
            snapped = false
            Touch.held()
            if !pulls { told(.menu(what, at)) } else { told(.moved) }
        case .changed where pulls:
            let snaps = korat_pull(Float(at.x), Float(at.y))
            if snaps != snapped, snaps { Touch.ticked() }
            snapped = snaps
            pullAlong(at)
            wake()
        case .ended where pulls:
            stopMoving()
            let what = Core.shared.act("let_go", xy(at))
            switch what.did.string {
            case "menu": told(.menu(J(["on": "node"]), at))
            case "search": told(.newNode)
            case "wire" where snapped: Touch.ticked()
            default: break
            }
            pulls = false
        case .cancelled, .failed:
            if pulls { Core.shared.act("forget") }
            pulls = false
            stopMoving()
        default: break
        }
    }

    /// Near an edge the view goes along, the faster the nearer.
    private func pullAlong(_ at: CGPoint) {
        let band: CGFloat = 56, most: CGFloat = 620
        let push = { (v: CGFloat, low: CGFloat, high: CGFloat) -> CGFloat in
            if v < low + band { return min((low + band - v) / band, 1) }
            if v > high - band { return -min((v - high + band) / band, 1) }
            return 0
        }
        let v = CGVector(dx: push(at.x, 0, bounds.width) * most, dy: push(at.y, safeAreaInsets.top, bounds.height - safeAreaInsets.bottom) * most)
        moving = v == .zero ? nil : .edge(v)
    }

    /// The menu of a place, as the system's: from a button nobody sees.
    func show(_ menu: UIMenu, at p: CGPoint) {
        subviews.filter { $0 is Anchor }.forEach { $0.removeFromSuperview() }
        let b = Anchor(frame: CGRect(x: p.x, y: p.y, width: 1, height: 1))
        b.menu = menu
        b.showsMenuAsPrimaryAction = true
        b.preferredMenuElementOrder = .fixed
        b.isAccessibilityElement = false
        addSubview(b)
        b.performPrimaryAction()
    }

    // MARK: a keyboard

    override var canBecomeFirstResponder: Bool { true }

    private let back = CoreUndo()
    override var undoManager: UndoManager? { back }

    override var keyCommands: [UIKeyCommand]? {
        let one = { (input: String, flags: UIKeyModifierFlags, title: String) in
            UIKeyCommand(title: T(title), action: #selector(CanvasView.key), input: input, modifierFlags: flags, discoverabilityTitle: T(title))
        }
        return [
            one("z", .command, "撤销"), one("z", [.command, .shift], "重做"), one("a", .command, "全选"), one("c", .command, "复制"), one("v", .command, "粘贴"), one("d", .command, "创建副本"), one("b", .command, "忽略"),
            one("g", .command, "创建分组"), one("e", [.command, .shift], "转换为子图"), one("0", .command, "适应窗口"), one("\r", .command, "运行"), one(UIKeyCommand.inputDelete, [], "删除"), one("\u{8}", [], "删除"), one(UIKeyCommand.inputEscape, [], "取消"),
        ]
    }

    @objc private func key(_ k: UIKeyCommand) {
        let core = Core.shared
        let chosen = core.canvas.chosen.ids.list.map(\.u64)
        switch (k.input, k.modifierFlags.contains(.shift)) {
        case ("z", false): core.act("undo")
        case ("z", true): core.act("redo")
        case ("a", _): core.act("select_all")
        case ("c", _): Clip.copy()
        case ("v", _): Clip.paste(at: CGPoint(x: bounds.midX, y: bounds.midY))
        case ("d", _): core.act("duplicate")
        case ("b", _): core.act("bypass", ["ids": chosen])
        case ("g", _): core.act("group")
        case ("e", _): core.act("pack")
        case ("0", _): showAll()
        case ("\r", _): core.act("run")
        case (UIKeyCommand.inputDelete, _), ("\u{8}", _): core.act("remove", ["ids": chosen])
        default:
            core.act("forget")
            core.act("select", ["ids": []])
        }
    }
}

/// Where a menu comes from: never under a finger itself, and gone with its menu.
private final class Anchor: UIButton {
    override func point(inside point: CGPoint, with event: UIEvent?) -> Bool { false }
    override func contextMenuInteraction(_ interaction: UIContextMenuInteraction, willEndFor configuration: UIContextMenuConfiguration, animator: (any UIContextMenuInteractionAnimating)?) {
        super.contextMenuInteraction(interaction, willEndFor: configuration, animator: animator)
        if let animator { animator.addCompletion { [weak self] in self?.removeFromSuperview() } } else { removeFromSuperview() }
    }
}

extension CanvasView: UIGestureRecognizerDelegate {
    func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
        // (two fingers move and zoom at once; what is held moves alone)
        (g === pan && other === pinch) || (g === pinch && other === pan) || (g === tap && other === double) || (g === double && other === tap)
    }

    func gestureRecognizer(_ g: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool { touch.view === self }
}

/// The system's own ways to go back (three fingers to the left, a shake) go back in the workflow.
private final class CoreUndo: UndoManager {
    override var canUndo: Bool { Core.shared.canvas.undo.yes }
    override var canRedo: Bool { Core.shared.canvas.redo.yes }
    override func undo() { Core.shared.act("undo") }
    override func redo() { Core.shared.act("redo") }
}

/// Nodes on the clipboard, as text: any Korat takes them.
enum Clip {
    static func copy() {
        guard let text = Core.shared.ask("copy").string else { return }
        UIPasteboard.general.string = text
    }

    static func paste(at p: CGPoint) {
        let board = UIPasteboard.general
        if let text = board.string, Core.shared.ask("is_clip", ["text": text]).yes {
            Core.shared.act("paste", ["text": text, "x": p.x, "y": p.y])
        } else if let png = board.image?.pngData() {
            let to = FileManager.default.temporaryDirectory.appending(path: T("粘贴") + " \(Int(Date.now.timeIntervalSince1970)).png")
            try? png.write(to: to)
            Core.shared.act("drop", ["paths": [to.path], "x": p.x, "y": p.y])
        } else {
            Core.shared.say(T("剪贴板里没有节点或图片"), error: true)
        }
    }
}
