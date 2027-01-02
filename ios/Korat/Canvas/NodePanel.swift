import PhotosUI
import SwiftUI

/// What the panel shows. Its lists and editors open within it, one behind the other.
struct PanelContent: View {
    @State private var desk = Desk.shared
    var body: some View {
        NavigationStack {
            Group {
                switch desk.panel {
                case .node: NodePanel()
                case .add(let at, let wire): AddNode(at: at, wire: wire)
                case .queue: QueuePanel()
                case nil: Color.clear
                }
            }
            .inPanel()
        }
        .tint(P.text)
    }
}

/// All of a node that can be set, one under another, as high as a finger needs: what is a row of ten points on the canvas is one of its own here.
struct NodePanel: View {
    @State private var core = Core.shared
    @State private var desk = Desk.shared
    @State private var lit = ""

    var body: some View {
        let n = core.node
        ScrollViewReader { to in
            ScrollView {
                LazyVStack(spacing: 0) {
                    if let why = n.why.string { Why(words: why) }
                    switch n.kind.string {
                    case "node": NodeParts(n: n, lit: lit)
                    case "pack": PackParts(n: n)
                    case "group": GroupParts(n: n)
                    default: Nothing(T("点一个节点"))
                    }
                }
                .padding(.bottom, 24)
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: "\(n.id.u64) \(desk.key)", initial: true) { show(to) }
        }
        .foregroundStyle(P.text)
        .safeAreaInset(edge: .top, spacing: 0) { head(n) }
        .toolbar(.hidden, for: .navigationBar)
        .id(n.id.u64)
        .onChange(of: n.exists) { if !n.exists, desk.panel == .node { desk.panel = nil } }
    }

    /// Goes to the option that was touched, and lights it for a moment.
    private func show(_ to: ScrollViewProxy) {
        let key = desk.key
        guard !key.isEmpty else { return }
        desk.key = ""
        Task {
            try? await Task.sleep(for: .milliseconds(60))
            withAnimation(.snappy) { to.scrollTo(key, anchor: .center) }
            lit = key
            try? await Task.sleep(for: .milliseconds(900))
            withAnimation(.easeOut(duration: 0.4)) { lit = "" }
        }
    }

    private func head(_ n: J) -> some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 1) {
                Text(n.title.text).font(.headline).lineLimit(1)
                if let line = under(n) { Text(line).font(.caption).foregroundStyle(n.state.string == "running" ? P.eye : P.sub).lineLimit(1) }
            }
            .frame(maxWidth: .infinity, alignment: .leading).contentShape(.rect)
            .onTapGesture { desk.renaming = (n.id.u64, n.title.text) }
            .accessibilityHint(T("重命名"))
            MenuButton { NodeMenu.of([n.id.u64]) }.frame(width: 40, height: 40)
            RunButton(small: true)
        }
        .padding(.leading, 16).padding(.trailing, 12).padding(.top, 14).padding(.bottom, 8)
        .background(P.tile).overlay(alignment: .bottom) { P.divider.frame(height: 1 / 3) }
    }

    private func under(_ n: J) -> String? {
        if n.bypassed.yes { return T("已忽略") }
        switch n.state.string {
        case "running": return n.step.exists ? "\(n.step[0].int)/\(n.step[1].int)" : T("运行中")
        case "failed": return T("出错")
        case "done": if let ms = n.ms.number, ms >= 1000 { return T("{} 秒", String(format: "%.1f", ms / 1000)) }
        default: break
        }
        return n.own.text.isEmpty || n.called.text == n.title.text ? nil : n.called.string
    }
}

/// Why something failed, all of it, to be read and copied.
struct Why: View {
    let words: String
    var body: some View {
        Text(words).font(.footnote).foregroundStyle(P.red).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(12)
            .background(P.red.opacity(0.1), in: .rect(cornerRadius: P.corner)).padding(.horizontal, 16).padding(.vertical, 10)
    }
}

private struct NodeParts: View {
    let n: J
    let lit: String

    var body: some View {
        let id = n.id.u64
        if let kind = n.loads.string { LoaderPart(id: id, kind: kind, file: n.file.string, mask: n.mask.yes) }
        if !n.shown.list.isEmpty { ShownPart(files: n.shown.list) }
        ForEach(Array(n.texts.strings.enumerated()), id: \.offset) { _, t in
            Text(t).font(.subheadline).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(12).well().padding(.horizontal, 16).padding(.vertical, 6)
        }
        ForEach(options, id: \.key.text) { o in
            OptionRow(id: id, o: o).id(o.key.text).background(P.solid.opacity(lit == o.key.text ? 0.12 : 0))
            FadeLine(inset: 16)
        }
        slots(T("输入"), n.inputs.list, out: false)
        slots(T("输出"), n.outputs.list, out: true)
        if let about = n.about.string, !about.isEmpty { Text(about).font(.caption).foregroundStyle(P.dim).frame(maxWidth: .infinity, alignment: .leading).padding(16) }
    }

    /// (What a loader's own part does is not a button once more.)
    private var options: [J] {
        n.options.list.filter { o in !(n.loads.exists && (o.opens.string == "upload" || o.from.text.hasPrefix("inputs:"))) }
    }

    @ViewBuilder private func slots(_ name: String, _ all: [J], out: Bool) -> some View {
        if !all.isEmpty {
            GroupName(name)
            // (inputs and outputs are in one list: a number alone would be there twice)
            ForEach(all.map { ("\(out ? "out" : "in")-\($0.k.int)", $0) }, id: \.0) { of, s in
                NavigationLink { Partners(id: n.id.u64, k: s.k.int, out: out, name: s.name.text) } label: { SlotRow(s: s, out: out) }.buttonStyle(.plain).accessibilityIdentifier("slot-\(of)")
                FadeLine(inset: 16)
            }
        }
    }
}

/// A slot of a node, and what is at the other end of its wire.
private struct SlotRow: View {
    let s: J
    let out: Bool
    var body: some View {
        HStack(spacing: 10) {
            Dot(color: s.color.text)
            Text(s.name.text).foregroundStyle(P.sub)
            if out, s.count.int > 1 { Text("×\(s.count.int)").font(.caption.monospacedDigit()).foregroundStyle(P.dim) }
            Spacer(minLength: 8)
            Text(end).lineLimit(1).foregroundStyle(missing ? P.red : wired ? P.text : P.dim)
            Image(systemName: "chevron.right").font(.caption2.weight(.semibold)).foregroundStyle(P.dim)
        }
        .font(.subheadline).padding(.horizontal, 16).frame(minHeight: 46).contentShape(.rect)
    }
    private var wired: Bool { out ? !s.to.list.isEmpty : s.from.exists }
    private var missing: Bool { !out && !wired && s.needed.yes }
    private var end: String {
        if out { return s.to.list.isEmpty ? T("未连接") : s.to.list.count == 1 ? s.to[0].title.text : T("{} 个节点", s.to.list.count) }
        return s.from.title.string ?? T("未连接")
    }
}

/// What a slot can be wired to, the nearest first. No wire has to be pulled for it.
struct Partners: View {
    let id: UInt64
    let k: Int
    let out: Bool
    let name: String
    @State private var all: [J] = []
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        ScrollView {
            LazyVStack(spacing: 0) {
                HStack(spacing: 10) {
                    way("在画布上选", "hand.tap") {
                        Core.shared.act("wait", ["id": id, "k": k, "out": out])
                        Desk.shared.panel = nil
                    }
                    way("新节点", "plus") {
                        Core.shared.act("wait", ["id": id, "k": k, "out": out])
                        Desk.shared.panel = .add(at: nil, wire: true)
                    }
                }
                .padding(.horizontal, 16).padding(.vertical, 10)
                if all.isEmpty { Nothing(T(out ? "没有能接的输入" : "没有能接的输出")) }
                ForEach(Array(all.enumerated()), id: \.offset) { _, p in
                    Button { flip(p) } label: {
                        HStack(spacing: 10) {
                            Dot(color: p.color.text)
                            Text(p.title.text).lineLimit(1)
                            Text(p.slot.text).foregroundStyle(P.dim).lineLimit(1)
                            Spacer(minLength: 8)
                            if p.on.yes { Image(systemName: "checkmark").font(.footnote.weight(.bold)) }
                        }
                        .font(.subheadline).padding(.horizontal, 16).frame(minHeight: 48).contentShape(.rect)
                    }
                    .buttonStyle(.plain).accessibilityAddTraits(p.on.yes ? .isSelected : [])
                    FadeLine(inset: 16)
                }
            }
            .padding(.bottom, 24)
        }
        .foregroundStyle(P.text).navigationTitle(name).navigationBarTitleDisplayMode(.inline).inPanel()
        .onAppear(perform: read)
    }

    private func way(_ title: String, _ icon: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) { Label(T(title), systemImage: icon).font(.footnote.weight(.semibold)).frame(maxWidth: .infinity).frame(height: 40).background(P.raise, in: .rect(cornerRadius: P.corner)) }.buttonStyle(.plain)
    }

    private func read() { all = Core.shared.ask("partners", ["id": id, "k": k, "out": out]).list }

    private func flip(_ p: J) {
        let node = p.node.u64, there = p.k.int
        let (from, o, to, port) = out ? (id, k, node, there) : (node, there, id, k)
        if p.on.yes { Core.shared.act("disconnect", ["to": to, "port": port]) } else { Core.shared.act("connect", ["from": from, "out": o, "to": to, "port": port]) }
        Touch.ticked()
        read()
        // (an input has one: that is it)
        if !out, !p.on.yes { dismiss() }
    }
}

/// The file a loader reads, seen, and the ways to give it another.
private struct LoaderPart: View {
    let id: UInt64
    let kind: String
    let file: String?
    let mask: Bool
    @State private var photo: PhotosPickerItem?
    @State private var files = false
    @State private var camera = false
    @State private var taking = false
    @State private var painting = false

    var body: some View {
        VStack(spacing: 10) {
            if let file {
                Thumb(path: file, kind: shownKind, side: 420, fill: false).frame(height: 190).frame(maxWidth: .infinity).background(P.well, in: .rect(cornerRadius: P.corner)).clipShape(.rect(cornerRadius: P.corner))
                    .overlay(alignment: .center) { if taking { ProgressView() } }
                    .onTapGesture { Desk.shared.viewing = Viewing(files: [Shown(path: file, kind: shownKind)]) }
                Text((file as NSString).lastPathComponent).font(.caption).foregroundStyle(P.dim).lineLimit(1).truncationMode(.middle)
            }
            HStack(spacing: 8) {
                if kind == "image" || kind == "video" {
                    PhotosPicker(selection: $photo, matching: kind == "image" ? .images : .videos, preferredItemEncoding: .current) { Face("相册", "photo.on.rectangle") }
                }
                if kind == "image" { Button { camera = true } label: { Face("拍照", "camera") } }
                Button { files = true } label: { Face("文件", "folder") }
                NavigationLink { AssetPick(id: id, kind: kind) } label: { Face("资产", "square.grid.2x2") }
            }
            .buttonStyle(.plain)
            if kind == "image", file != nil {
                Button { painting = true } label: { Label(T(mask ? "编辑遮罩…" : "画遮罩…"), systemImage: "paintbrush.pointed").font(.footnote.weight(.semibold)).frame(maxWidth: .infinity).frame(height: 40).background(P.raise, in: .rect(cornerRadius: P.corner)) }.buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .onChange(of: photo) { if let photo { take(photo) } }
        .fileImporter(isPresented: $files, allowedContentTypes: Files.types(kind)) { r in
            if case .success(let url) = r, let own = Files.taken(url) { give(own) }
        }
        .fullScreenCover(isPresented: $camera) { Camera { if let u = $0 { give(u) } }.ignoresSafeArea() }
        .fullScreenCover(isPresented: $painting) { MaskEditor(id: id) }
    }

    private var shownKind: String { kind == "file" ? "file" : kind }

    private func give(_ url: URL) { Core.shared.act("put_file", ["id": id, "path": url.path]) }

    private func take(_ item: PhotosPickerItem) {
        taking = true
        Task {
            defer { (taking, photo) = (false, nil) }
            guard let got = try? await item.loadTransferable(type: PickedFile.self) else { return Core.shared.say(T("读不出这张照片"), error: true) }
            give(got.url)
        }
    }
}

private struct Face: View {
    let title: String
    let icon: String
    nonisolated init(_ title: String, _ icon: String) { (self.title, self.icon) = (title, icon) }
    var body: some View {
        VStack(spacing: 4) {
            Image(systemName: icon).font(.system(size: 17))
            Text(T(title)).font(.caption2)
        }
        .foregroundStyle(P.text).frame(maxWidth: .infinity).frame(height: 54).background(P.raise, in: .rect(cornerRadius: P.corner))
    }
}

/// What a node shows: a tap opens it.
private struct ShownPart: View {
    let files: [J]
    var body: some View {
        let all = files.compactMap { f in f.file.string.map { Shown(path: $0, kind: f.kind.text) } }
        ScrollView(.horizontal) {
            LazyHStack(spacing: 8) {
                ForEach(Array(all.enumerated()), id: \.offset) { i, f in
                    Thumb(path: f.path, kind: f.kind, side: 180).frame(width: 150, height: 150).background(P.well).clipShape(.rect(cornerRadius: P.corner)).onTapGesture { Desk.shared.viewing = Viewing(files: all, at: i) }
                }
            }
            .padding(.horizontal, 16)
        }
        .scrollIndicators(.hidden).frame(height: 150).padding(.vertical, 12)
    }
}

private struct PackParts: View {
    let n: J
    var body: some View {
        VStack(spacing: 12) {
            Text(T("{} 个节点", n.count.int)).font(.subheadline).foregroundStyle(P.sub)
            Button(T("打开")) {
                Core.shared.act("open_pack", ["id": n.id.u64])
                Desk.shared.panel = nil
                CanvasView.shared.showAll()
            }
            .buttonStyle(.solid)
        }
        .frame(maxWidth: .infinity).padding(24)
    }
}

private struct GroupParts: View {
    let n: J
    var body: some View {
        GroupName(T("颜色"))
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 44))], spacing: 8) {
            ForEach(Array(n.colors.list.enumerated()), id: \.offset) { i, c in
                Button { Core.shared.act("group_color", ["id": n.id.u64, "color": i]) } label: {
                    Circle().fill(Color(hex: c.color.text) ?? P.dim).frame(width: 30, height: 30).overlay { if n.color.int == i { Circle().strokeBorder(P.text, lineWidth: 2).padding(-4) } }.frame(width: 44, height: 44)
                }
                .buttonStyle(.plain).accessibilityLabel(c.name.text)
            }
        }
        .padding(.horizontal, 16)
    }
}
