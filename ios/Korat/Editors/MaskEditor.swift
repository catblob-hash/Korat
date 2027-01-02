import SwiftUI
import UIKit

/// A mask painted on a loader's picture with a finger or a pencil. One finger paints, two move the picture and bring it near.
struct MaskEditor: View {
    let id: UInt64
    @State private var board = MaskBoard()
    @State private var size = 0.06
    @State private var erases = false
    @State private var stepped = 0
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button(T("取消")) { dismiss() }
                Spacer()
                Round(icon: "arrow.uturn.backward", name: "撤销", on: stepped >= 0 && board.canUndo) { board.undo() }
                Round(icon: "arrow.uturn.forward", name: "重做", on: stepped >= 0 && board.canRedo) { board.redo() }
                Spacer()
                Button(T("完成")) { save() }.fontWeight(.semibold).accessibilityIdentifier("mask-done")
            }
            .padding(.horizontal, 16).frame(height: 50)
            Board(board: board).clipped()
            HStack(spacing: 14) {
                Picker("", selection: $erases) {
                    Image(systemName: "paintbrush.pointed").accessibilityLabel(T("画笔")).tag(false)
                    Image(systemName: "eraser").accessibilityLabel(T("橡皮")).tag(true)
                }
                .pickerStyle(.segmented).frame(width: 110)
                Slider(value: $size, in: 0.005...0.3).tint(P.dim).accessibilityLabel(T("大小"))
                Menu(T("更多"), systemImage: "ellipsis") {
                    Button(T("反选"), systemImage: "circle.righthalf.filled") { board.invert() }
                    Button(T("清除"), systemImage: "trash", role: .destructive) { board.clear() }
                }
                .labelStyle(.iconOnly).frame(width: 44, height: 44)
            }
            .padding(.horizontal, 16).padding(.vertical, 6)
        }
        .background(P.ground).foregroundStyle(P.text).tint(P.text).notices()
        .onAppear {
            board.changed = { stepped += 1 }
            let m = Core.shared.ask("mask", ["id": id])
            if let p = m.picture.string { board.open(p, w: m.w.int, h: m.h.int, mask: m.mask.string) } else { dismiss() }
        }
        .onChange(of: size, initial: true) { board.size = size }
        .onChange(of: erases) { board.erases = erases }
    }

    private func save() {
        guard let to = board.write() else { return dismiss() }
        Core.shared.act("set_mask", ["id": id, "path": to.path])
        dismiss()
    }

    private struct Board: UIViewRepresentable {
        let board: MaskBoard
        func makeUIView(context: Context) -> MaskBoard { board }
        func updateUIView(_ v: MaskBoard, context: Context) {}
    }
}

/// The picture and the mask on it. The mask is a byte a pixel at the picture's own size; a stroke draws into it and shows only the part it changed.
final class MaskBoard: UIView {
    var size = 0.06
    var erases = false
    var changed: () -> Void = {}

    private let sheet = UIView()
    private let picture = UIImageView()
    private let tint = CALayer()
    private var ink: CGContext?
    private var (w, h) = (1, 1)
    private var last: CGPoint?
    private var back: [Data] = []
    private var ahead: [Data] = []
    private var zoom: CGFloat = 1
    private var shift = CGPoint.zero
    private var due = false

    init() {
        super.init(frame: .zero)
        isMultipleTouchEnabled = true
        clipsToBounds = true
        addSubview(sheet)
        sheet.addSubview(picture)
        tint.contentsGravity = .resize
        tint.opacity = 0.6
        sheet.layer.addSublayer(tint)
        let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinched)), pan = UIPanGestureRecognizer(target: self, action: #selector(panned)), draw = Draws(target: self, action: #selector(drawn))
        (pan.minimumNumberOfTouches, pan.maximumNumberOfTouches) = (2, 2)
        for g in [pinch, pan, draw] as [UIGestureRecognizer] {
            g.delegate = self
            addGestureRecognizer(g)
        }
    }
    required init?(coder: NSCoder) { fatalError() }

    var canUndo: Bool { !back.isEmpty }
    var canRedo: Bool { !ahead.isEmpty }

    func open(_ path: String, w: Int, h: Int, mask: String?) {
        (self.w, self.h) = (w, h)
        picture.image = Thumbs.picture(path, 2400)
        ink = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        ink?.setFillColor(gray: 0, alpha: 1)
        ink?.fill(CGRect(x: 0, y: 0, width: w, height: h))
        if let mask, let i = UIImage(contentsOfFile: mask)?.cgImage { ink?.draw(i, in: CGRect(x: 0, y: 0, width: w, height: h)) }
        setNeedsLayout()
        show()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard bounds.width > 0 else { return }
        let k = min(bounds.width / CGFloat(w), bounds.height / CGFloat(h))
        let s = CGSize(width: CGFloat(w) * k, height: CGFloat(h) * k)
        sheet.transform = .identity
        sheet.frame = CGRect(x: (bounds.width - s.width) / 2, y: (bounds.height - s.height) / 2, width: s.width, height: s.height)
        picture.frame = sheet.bounds
        tint.frame = sheet.bounds
        place()
    }

    private func place() { sheet.transform = CGAffineTransform(translationX: shift.x, y: shift.y).scaledBy(x: zoom, y: zoom) }

    /// The mask in the colour it is seen in, once a frame at most.
    private func show() {
        guard !due else { return }
        due = true
        DispatchQueue.main.async { [self] in
            due = false
            guard let grey = ink?.makeImage(), let of = grey.dataProvider, let alpha = CGImage(maskWidth: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: grey.bytesPerRow, provider: of, decode: [1, 0], shouldInterpolate: true) else { return }
            // (the layer's colour through the mask)
            let m = tint.mask ?? CALayer()
            m.frame = tint.bounds
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            tint.backgroundColor = rgb(0xFF453A).cgColor
            let k = min(1, 1400 / CGFloat(max(w, h)))
            let size = CGSize(width: CGFloat(w) * k, height: CGFloat(h) * k)
            let f = UIGraphicsImageRendererFormat()
            f.scale = 1
            m.contents = UIGraphicsImageRenderer(size: size, format: f).image { c in
                c.cgContext.translateBy(x: 0, y: size.height)
                c.cgContext.scaleBy(x: 1, y: -1)
                c.cgContext.clip(to: CGRect(origin: .zero, size: size), mask: alpha)
                UIColor.black.setFill()
                c.fill(CGRect(origin: .zero, size: size))
            }.cgImage
            tint.mask = m
            CATransaction.commit()
        }
    }

    // MARK: strokes

    private func now() -> Data? { ink.flatMap { c in c.data.map { Data(bytes: $0, count: c.bytesPerRow * h) } } }
    private func put(_ d: Data) {
        guard let c = ink, let to = c.data else { return }
        d.copyBytes(to: to.assumingMemoryBound(to: UInt8.self), count: min(d.count, c.bytesPerRow * h))
        show()
        changed()
    }
    /// (Steps are kept packed: a mask is mostly the same.)
    private func pack(_ d: Data) -> Data { (try? (d as NSData).compressed(using: .lz4) as Data) ?? d }
    private func unpack(_ d: Data) -> Data { (try? (d as NSData).decompressed(using: .lz4) as Data) ?? d }

    private func step() {
        if let d = now() { back.append(pack(d)) }
        if back.count > 40 { back.removeFirst() }
        ahead = []
        changed()
    }
    func undo() {
        guard let d = back.popLast(), let n = now() else { return }
        ahead.append(pack(n))
        put(unpack(d))
    }
    func redo() {
        guard let d = ahead.popLast(), let n = now() else { return }
        back.append(pack(n))
        put(unpack(d))
    }
    func clear() {
        step()
        ink?.setFillColor(gray: 0, alpha: 1)
        ink?.fill(CGRect(x: 0, y: 0, width: w, height: h))
        show()
    }
    func invert() {
        step()
        guard let c = ink, let p = c.data?.assumingMemoryBound(to: UInt8.self) else { return }
        for i in 0..<c.bytesPerRow * h { p[i] = 255 - p[i] }
        show()
    }

    /// The mask as a file: white where it is masked.
    func write() -> URL? {
        guard let i = ink?.makeImage(), let d = UIImage(cgImage: i).pngData() else { return nil }
        let to = FileManager.default.temporaryDirectory.appending(path: "mask_\(UUID().uuidString.prefix(8)).png")
        return (try? d.write(to: to)) == nil ? nil : to
    }

    @objc private func drawn(_ g: Draws) {
        let p = g.location(in: sheet)
        let at = CGPoint(x: p.x / sheet.bounds.width * CGFloat(w), y: (1 - p.y / sheet.bounds.height) * CGFloat(h))
        // (as wide on the screen however near the picture is)
        let wide = CGFloat(size) * CGFloat(max(w, h)) / zoom
        switch g.state {
        case .began:
            step()
            line(at, at, wide)
        case .changed: line(last ?? at, at, wide)
        case .cancelled: undo()
        default: break
        }
        last = g.state == .began || g.state == .changed ? at : nil
    }

    private func line(_ a: CGPoint, _ b: CGPoint, _ wide: CGFloat) {
        guard let c = ink else { return }
        c.setStrokeColor(gray: erases ? 0 : 1, alpha: 1)
        c.setLineWidth(wide)
        c.setLineCap(.round)
        c.move(to: a)
        c.addLine(to: CGPoint(x: b.x + (a == b ? 0.01 : 0), y: b.y))
        c.strokePath()
        show()
    }

    @objc private func pinched(_ g: UIPinchGestureRecognizer) {
        let at = g.location(in: self), mid = CGPoint(x: bounds.midX + shift.x, y: bounds.midY + shift.y)
        let to = min(max(zoom * g.scale, 1), 12), k = to / zoom
        shift = CGPoint(x: shift.x + (at.x - mid.x) * (1 - k), y: shift.y + (at.y - mid.y) * (1 - k))
        zoom = to
        g.scale = 1
        if zoom == 1, g.state == .ended { UIView.animate(withDuration: 0.2) { self.shift = .zero; self.place() } } else { place() }
    }
    @objc private func panned(_ g: UIPanGestureRecognizer) {
        let by = g.translation(in: self)
        shift = CGPoint(x: shift.x + by.x, y: shift.y + by.y)
        g.setTranslation(.zero, in: self)
        place()
    }
}

extension MaskBoard: UIGestureRecognizerDelegate {
    func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool { !(g is Draws) && !(other is Draws) }
}

/// One finger that draws. A second one that comes at once means the picture is to be moved: nothing was drawn.
final class Draws: UIGestureRecognizer {
    private var began = Date.distantPast
    override func touchesBegan(_ t: Set<UITouch>, with e: UIEvent) {
        if (e.touches(for: self)?.count ?? 1) > 1 {
            state = state == .possible ? .failed : Date.now.timeIntervalSince(began) < 0.35 ? .cancelled : .ended
        } else {
            began = .now
            state = .began
        }
    }
    override func touchesMoved(_ t: Set<UITouch>, with e: UIEvent) { if state == .began || state == .changed { state = .changed } }
    override func touchesEnded(_ t: Set<UITouch>, with e: UIEvent) { if state == .began || state == .changed { state = .ended } }
    override func touchesCancelled(_ t: Set<UITouch>, with e: UIEvent) { if state == .began || state == .changed { state = .cancelled } }
}
