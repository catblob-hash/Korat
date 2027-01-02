import AVFoundation
import SwiftUI

/// What is to be cut out, pointed at on the picture: a tap is a point, a drag a box, a tap on a mark takes it away. Each object has a number and a colour; a mark can
/// also say what an object is not. On a video a slider picks the frame.
struct MarkEditor: View {
    let id: UInt64
    let key: String
    @State private var marks: [Mark] = []
    @State private var colors: [String] = []
    @State private var picture: UIImage?
    @State private var path: String?
    @State private var film = false
    @State private var frames = 1
    @State private var rate = 24.0
    @State private var frame = 0.0
    @State private var object = 1
    @State private var not = false
    @State private var box: CGRect?
    @Environment(\.dismiss) private var dismiss

    struct Mark: Equatable {
        var object: Int, frame: Int, keep: Bool
        var point: CGPoint?
        var box: CGRect?
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button(T("取消")) { dismiss() }
                Spacer()
                Round(icon: "trash", name: "清除", on: !marks.isEmpty) { marks = [] }
                Button(T("完成")) { save() }.fontWeight(.semibold)
            }
            .padding(.horizontal, 16).frame(height: 50)
            if let picture { stage(picture).padding(12) } else { Nothing(T("先运行前面的节点，或接上图像")).frame(maxHeight: .infinity) }
            if film { Slider(value: $frame, in: 0...Double(max(frames - 1, 1)), step: 1).tint(P.dim).padding(.horizontal, 16) }
            HStack(spacing: 10) {
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        ForEach(1...(max(marks.map(\.object).max() ?? 0, object) + 1), id: \.self) { n in
                            Button { object = n } label: { Text("\(n)").font(.subheadline.weight(.bold).monospacedDigit()).foregroundStyle(.white).frame(width: 40, height: 40).background(color(n), in: .circle).overlay { if object == n { Circle().strokeBorder(P.text, lineWidth: 2.5) } } }.buttonStyle(.plain).accessibilityLabel(T("对象 {}", n))
                        }
                    }
                }
                .scrollIndicators(.hidden)
                Toggle(T("负向"), isOn: $not).toggleStyle(.button).tint(P.red)
            }
            .padding(.horizontal, 16).padding(.vertical, 10)
        }
        .background(P.ground).foregroundStyle(P.text).tint(P.text)
        .onAppear(perform: open)
        .task(id: Int(frame)) { await show() }
    }

    private func color(_ n: Int) -> Color { colors.isEmpty ? .blue : Color(hex: colors[(n - 1) % colors.count]) ?? .blue }

    private func stage(_ i: UIImage) -> some View {
        GeometryReader { g in
            let k = min(g.size.width / i.size.width, g.size.height / i.size.height)
            let size = CGSize(width: i.size.width * k, height: i.size.height * k)
            ZStack(alignment: .topLeading) {
                Image(uiImage: i).resizable()
                ForEach(Array(marks.enumerated()), id: \.offset) { _, m in if !film || m.frame == Int(frame) { mark(m, size) } }
                if let box { outline(box, color(object), size) }
            }
            .frame(width: size.width, height: size.height).contentShape(.rect)
            .gesture(DragGesture(minimumDistance: 0).onChanged { d in
                box = hypot(d.translation.width, d.translation.height) > 12 ? rect(d, size) : nil
            }.onEnded { d in
                box = nil
                let p = CGPoint(x: min(max(d.location.x / size.width, 0), 1), y: min(max(d.location.y / size.height, 0), 1))
                if hypot(d.translation.width, d.translation.height) > 12 {
                    marks.append(Mark(object: object, frame: film ? Int(frame) : 0, keep: !not, box: rect(d, size)))
                } else if let at = marks.lastIndex(where: { near($0, p, size) }) { marks.remove(at: at) } else { marks.append(Mark(object: object, frame: film ? Int(frame) : 0, keep: !not, point: p)) }
                Touch.ticked()
            })
            .position(x: g.size.width / 2, y: g.size.height / 2)
        }
    }

    private func rect(_ d: DragGesture.Value, _ size: CGSize) -> CGRect {
        let c = { (v: CGFloat, of: CGFloat) in min(max(v / of, 0), 1) }
        let (x0, y0, x1, y1) = (c(d.startLocation.x, size.width), c(d.startLocation.y, size.height), c(d.location.x, size.width), c(d.location.y, size.height))
        return CGRect(x: min(x0, x1), y: min(y0, y1), width: abs(x0 - x1), height: abs(y0 - y1))
    }

    private func near(_ m: Mark, _ p: CGPoint, _ size: CGSize) -> Bool {
        guard !film || m.frame == Int(frame) else { return false }
        let far = { (a: CGPoint) in hypot((a.x - p.x) * size.width, (a.y - p.y) * size.height) }
        if let q = m.point { return far(q) < 22 }
        // (a box is taken away by its number)
        return m.box.map { far($0.origin) < 26 } ?? false
    }

    @ViewBuilder private func mark(_ m: Mark, _ size: CGSize) -> some View {
        if let p = m.point {
            Image(systemName: m.keep ? "plus" : "minus").font(.system(size: 13, weight: .black)).foregroundStyle(.white).frame(width: 26, height: 26).background(color(m.object), in: .circle).overlay { Circle().strokeBorder(.white, lineWidth: 2) }.position(x: p.x * size.width, y: p.y * size.height)
        }
        if let b = m.box {
            outline(b, color(m.object), size, dashed: !m.keep)
            Text("\(m.object)").font(.caption.weight(.bold)).foregroundStyle(.white).frame(width: 24, height: 24).background(color(m.object), in: .circle).position(x: b.minX * size.width, y: b.minY * size.height)
        }
    }

    private func outline(_ b: CGRect, _ c: Color, _ size: CGSize, dashed: Bool = false) -> some View {
        Rectangle().strokeBorder(c, style: StrokeStyle(lineWidth: 2, dash: dashed ? [6, 4] : [])).background(c.opacity(0.15)).frame(width: b.width * size.width, height: b.height * size.height).offset(x: b.minX * size.width, y: b.minY * size.height)
    }

    private func open() {
        let m = Core.shared.ask("marks", ["id": id, "key": key])
        colors = m.colors.strings
        marks = m.marks.list.map { j in
            let b = j.box.list.compactMap(\.number)
            return Mark(object: max(j.object.int, 1), frame: j.frame.int, keep: j.keep.raw == nil || j.keep.yes, point: b.count == 4 ? nil : CGPoint(x: j.x.number ?? 0, y: j.y.number ?? 0), box: b.count == 4 ? CGRect(x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1]) : nil)
        }
        (path, film) = (m.on.string, m.video.yes)
        frame = Double(marks.first?.frame ?? 0)
        guard film, let path else { return Task { await show() }.cancelNever() }
        Task {
            let a = AVURLAsset(url: URL(filePath: path))
            guard let t = try? await a.loadTracks(withMediaType: .video).first, let (r, d) = try? await (t.load(.nominalFrameRate), a.load(.duration)) else { return }
            rate = Double(r)
            frames = max(Int((d.seconds * rate).rounded()), 1)
            await show()
        }
    }

    private func show() async {
        guard let path else { return }
        if !film { return picture = Thumbs.picture(path, 2000) }
        let g = AVAssetImageGenerator(asset: AVURLAsset(url: URL(filePath: path)))
        g.appliesPreferredTrackTransform = true
        (g.requestedTimeToleranceBefore, g.requestedTimeToleranceAfter) = (.zero, .zero)
        g.maximumSize = CGSize(width: 1600, height: 1600)
        if let i = try? await g.image(at: CMTime(seconds: (frame + 0.5) / rate, preferredTimescale: 60000)).image, !Task.isCancelled { picture = UIImage(cgImage: i) }
    }

    private func save() {
        let r4 = { (v: CGFloat) in (Double(v) * 1e4).rounded() / 1e4 }
        let all = marks.map { m in
            var o: [String: Any] = ["object": m.object]
            if let p = m.point { (o["x"], o["y"]) = (r4(p.x), r4(p.y)) }
            if let b = m.box { o["box"] = [r4(b.minX), r4(b.minY), r4(b.maxX), r4(b.maxY)] }
            if m.frame > 0 { o["frame"] = m.frame }
            if !m.keep { o["keep"] = false }
            return o
        }
        Core.shared.act("set_marks", ["id": id, "key": key, "marks": all])
        dismiss()
    }
}

private extension Task {
    func cancelNever() {}
}

/// What each LoRA of a loader has besides its strength.
struct LoraOptions: View {
    let id: UInt64
    @State private var all: [J] = []
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 0) {
                    ForEach(Array(all.enumerated()), id: \.offset) { row, l in
                        GroupName(l.name.text)
                        ForEach(l.options.list, id: \.key.text) { o in
                            LoraOption(id: id, row: row, o: o, changed: read)
                            FadeLine(inset: 16)
                        }
                    }
                }
                .padding(.bottom, 24)
            }
            .scrollDismissesKeyboard(.interactively).page().navigationTitle(T("LoRA 选项")).navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button(T("完成")) { dismiss() } } }
        }
        .onAppear(perform: read)
    }
    private func read() { all = Core.shared.ask("lora_more", ["id": id]).list }
}

private struct LoraOption: View {
    let id: UInt64
    let row: Int
    let o: J
    let changed: () -> Void
    @State private var typed = ""
    @FocusState private var on: Bool

    private func set(_ v: Any) {
        Core.shared.act("set_lora_more", ["id": id, "row": row, "key": o.key.text, "value": v])
        changed()
    }

    var body: some View {
        if o.kind.string == "toggle" {
            Toggle(isOn: .init(get: { o.value.exists ? o.value.yes : o.start.yes }, set: { set($0) })) { Text(o.name.text).foregroundStyle(P.sub) }.font(.subheadline).tint(P.dim).padding(.horizontal, 16).frame(minHeight: 46)
        } else {
            Line(o.name.text) {
                TextField(o.hint.text, text: $typed).focused($on).multilineTextAlignment(.trailing).keyboardType(.numbersAndPunctuation).autocorrectionDisabled().submitLabel(.done).padding(.horizontal, 10).frame(height: 36).frame(maxWidth: 200).well()
            }
            .onAppear { typed = o.value.string ?? o.value.number.map { $0.formatted(.number.grouping(.never)) } ?? "" }
            .onChange(of: on) {
                guard !on else { return }
                if typed.isEmpty { set(NSNull()) } else if o.kind.string == "number" { if let n = Double(typed) { set(n) } } else { set(typed) }
            }
        }
    }
}
