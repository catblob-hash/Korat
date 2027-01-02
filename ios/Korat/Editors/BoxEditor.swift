import SwiftUI

/// Boxes drawn on the shape of the picture that is to be: a layout's things and words, or regions with a prompt each. A drag on the ground draws one, a drag on
/// one moves it, its corner sizes it; what it holds is set under the picture.
struct BoxEditor: View {
    let id: UInt64
    @State private var boxes: [Box] = []
    @State private var meta = ""
    @State private var shape = CGSize(width: 1024, height: 1024)
    @State private var regions = false
    @State private var on: Int?
    @State private var label = "object"
    @State private var drag: Drag?
    @State private var back: [[Box]] = []
    @State private var ahead: [[Box]] = []
    @Environment(\.dismiss) private var dismiss

    struct Box: Equatable {
        var label = "object", caption = "", text = "", palette = ""
        var r = CGRect.zero
    }
    private enum Drag { case new(CGPoint), move(CGRect, CGPoint), size(CGRect, Bool, Bool) }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button(T("取消")) { dismiss() }
                Spacer()
                Round(icon: "arrow.uturn.backward", name: "撤销", on: !back.isEmpty) {
                    ahead.append(boxes)
                    boxes = back.removeLast()
                    on = nil
                }
                Round(icon: "arrow.uturn.forward", name: "重做", on: !ahead.isEmpty) {
                    back.append(boxes)
                    boxes = ahead.removeLast()
                    on = nil
                }
                Spacer()
                Button(T("完成")) { save() }.fontWeight(.semibold)
            }
            .padding(.horizontal, 16).frame(height: 50)
            stage.padding(16)
            ScrollView { fields.padding(.bottom, 24) }.scrollDismissesKeyboard(.interactively).frame(maxHeight: 300)
        }
        .background(P.ground).foregroundStyle(P.text).tint(P.text)
        .onAppear(perform: open)
    }

    private var stage: some View {
        GeometryReader { g in
            let k = min(g.size.width / shape.width, g.size.height / shape.height)
            let size = CGSize(width: shape.width * k, height: shape.height * k)
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 6).fill(P.well)
                ForEach(Array(boxes.enumerated()), id: \.offset) { i, b in
                    let c = color(b, i)
                    let r = CGRect(x: b.r.minX * size.width, y: b.r.minY * size.height, width: b.r.width * size.width, height: b.r.height * size.height)
                    ZStack(alignment: .topLeading) {
                        Rectangle().fill(c.opacity(on == i ? 0.28 : 0.14)).overlay { Rectangle().strokeBorder(c, lineWidth: on == i ? 2 : 1) }
                        Text(b.text.isEmpty ? b.caption : b.text).font(.caption2).lineLimit(3).padding(4)
                        if on == i { ForEach(0..<4, id: \.self) { q in Circle().fill(c).frame(width: 14, height: 14).position(x: q % 2 == 0 ? 0 : r.width, y: q < 2 ? 0 : r.height) } }
                    }
                    .frame(width: max(r.width, 1), height: max(r.height, 1)).offset(x: r.minX, y: r.minY)
                }
            }
            .frame(width: size.width, height: size.height).contentShape(.rect)
            .gesture(DragGesture(minimumDistance: 0).onChanged { pull($0, size) }.onEnded { drop($0, size) })
            .position(x: g.size.width / 2, y: g.size.height / 2)
        }
    }

    @ViewBuilder private var fields: some View {
        VStack(spacing: 10) {
            if !regions {
                Picker("", selection: .init(get: { on.map { boxes[$0].label } ?? label }, set: { v in
                    label = v
                    if let on { change { $0[on].label = v } }
                })) {
                    Text(T("物体")).tag("object")
                    Text(T("人物")).tag("character")
                    Text(T("文字")).tag("text")
                }
                .pickerStyle(.segmented)
            }
            if let i = on, boxes.indices.contains(i) {
                if !regions, boxes[i].label == "text" { words("写什么字", $boxes[i].text) }
                words(regions ? "提示词" : "描述", $boxes[i].caption)
                if !regions { words("配色", $boxes[i].palette) }
                Button(T("删除这个框"), systemImage: "trash", role: .destructive) {
                    change { $0.remove(at: i) }
                    on = nil
                }
                .font(.footnote.weight(.semibold)).tint(P.red).frame(height: 40)
            } else {
                Text(T("在上面拖出一个框")).font(.footnote).foregroundStyle(P.dim).frame(height: 40)
                if !regions { words("风格标签", $meta) }
            }
        }
        .padding(.horizontal, 16)
    }

    private func words(_ name: String, _ to: Binding<String>) -> some View { TextField(T(name), text: to, axis: .vertical).lineLimit(1...4).font(.subheadline).padding(12).well() }

    private func color(_ b: Box, _ i: Int) -> Color {
        if regions { return [Color(hex: "#4895EF"), Color(hex: "#F4A261"), Color(hex: "#2A9D8F"), Color(hex: "#E678C8"), Color(hex: "#BF5AF2")][i % 5] ?? .blue }
        return Color(hex: b.label == "character" ? "#F4A261" : b.label == "text" ? "#2A9D8F" : "#4895EF") ?? .blue
    }

    private func change(_ f: (inout [Box]) -> Void) {
        back.append(boxes)
        ahead = []
        f(&boxes)
    }

    private func pull(_ g: DragGesture.Value, _ size: CGSize) {
        let p = CGPoint(x: min(max(g.location.x / size.width, 0), 1), y: min(max(g.location.y / size.height, 0), 1))
        let a = CGPoint(x: min(max(g.startLocation.x / size.width, 0), 1), y: min(max(g.startLocation.y / size.height, 0), 1))
        if drag == nil {
            // (a finger is wide: the corners of the one chosen reach 24 points around)
            if let i = on, boxes.indices.contains(i) {
                let r = boxes[i].r
                let near = { (x: CGFloat, y: CGFloat) in hypot((x - a.x) * size.width, (y - a.y) * size.height) < 24 }
                for (left, top) in [(true, true), (false, true), (true, false), (false, false)] where near(left ? r.minX : r.maxX, top ? r.minY : r.maxY) { drag = .size(r, left, top) }
                if drag == nil, r.contains(a) { drag = .move(r, a) }
            }
            if drag == nil { drag = .new(a) }
            back.append(boxes)
            ahead = []
        }
        switch drag {
        case .new(let from):
            guard hypot(g.translation.width, g.translation.height) > 10 else { return }
            let r = CGRect(x: min(from.x, p.x), y: min(from.y, p.y), width: abs(from.x - p.x), height: abs(from.y - p.y))
            if back.last?.count == boxes.count { boxes.append(Box(label: regions ? "object" : label)) }
            on = boxes.count - 1
            boxes[boxes.count - 1].r = r
        case .move(let r, let from):
            guard let on else { return }
            boxes[on].r.origin = CGPoint(x: min(max(r.minX + p.x - from.x, 0), 1 - r.width), y: min(max(r.minY + p.y - from.y, 0), 1 - r.height))
        case .size(let r, let left, let top):
            guard let on else { return }
            let (x0, x1) = left ? (min(p.x, r.maxX - 0.02), r.maxX) : (r.minX, max(p.x, r.minX + 0.02))
            let (y0, y1) = top ? (min(p.y, r.maxY - 0.02), r.maxY) : (r.minY, max(p.y, r.minY + 0.02))
            boxes[on].r = CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
        case nil: break
        }
    }

    private func drop(_ g: DragGesture.Value, _ size: CGSize) {
        defer { drag = nil }
        if back.last == boxes { back.removeLast() }
        // (a tap: the smallest box there)
        if hypot(g.translation.width, g.translation.height) <= 10 {
            let p = CGPoint(x: g.location.x / size.width, y: g.location.y / size.height)
            on = boxes.indices.filter { boxes[$0].r.contains(p) }.min { boxes[$0].r.width * boxes[$0].r.height < boxes[$1].r.width * boxes[$1].r.height }
        } else if case .new = drag, let i = on, boxes[i].r.width < 0.02 || boxes[i].r.height < 0.02 {
            boxes.remove(at: i)
            on = nil
        }
    }

    private func open() {
        let b = Core.shared.ask("boxes", ["id": id])
        (regions, meta, shape) = (b.regions.yes, b.meta.text, CGSize(width: max(b.w.int, 1), height: max(b.h.int, 1)))
        boxes = b.boxes.list.map { j in
            let n = { (k: String) in j[k].number ?? 0 }
            return Box(label: j.label.text, caption: j.caption.text, text: j["text"].text, palette: j.palette.text, r: CGRect(x: n("x0"), y: n("y0"), width: n("x1") - n("x0"), height: n("y1") - n("y0")))
        }
    }

    private func save() {
        let all = boxes.map { ["label": $0.label, "caption": $0.caption, "text": $0.text, "palette": $0.palette, "x0": $0.r.minX, "y0": $0.r.minY, "x1": $0.r.maxX, "y1": $0.r.maxY] as [String: Any] }
        Core.shared.act("set_boxes", ["id": id, "boxes": all, "meta": meta])
        dismiss()
    }
}
