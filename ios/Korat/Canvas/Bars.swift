import SwiftUI

/// A round button of glass over the canvas.
struct Round: View {
    let icon: String
    let name: String
    var on = true
    let act: () -> Void
    var body: some View {
        Button(action: act) { Image(systemName: icon).font(.system(size: 17, weight: .medium)).frame(width: 44, height: 44).contentShape(.circle) }
            .buttonStyle(.plain).foregroundStyle(on ? P.text : P.dim.opacity(0.5)).disabled(!on).accessibilityLabel(T(name))
    }
}

/// Along the top: back to the instance, the workflow (its menu has the others), back and forth.
struct TopBar: View {
    @State private var core = Core.shared
    @State private var naming: Naming?
    @State private var typed = ""
    @State private var closing = false
    @State private var importing = false
    @State private var sharing: URL?

    enum Naming { case save, rename }

    private var tab: J { core.tabs.all.list.first { $0.id.u64 == core.tabs.on.u64 } ?? .none }

    var body: some View {
        HStack(spacing: 8) {
            Round(icon: "chevron.left", name: "返回") { Shell.shared.leaveCanvas() }.glassEffect(.regular.interactive(), in: .circle)
            menu
            HStack(spacing: 0) {
                Round(icon: "arrow.uturn.backward", name: "撤销", on: core.canvas.undo.yes) { core.act("undo") }
                Round(icon: "arrow.uturn.forward", name: "重做", on: core.canvas.redo.yes) { core.act("redo") }
            }
            .glassEffect(.regular.interactive(), in: .capsule)
        }
        .alert(T(naming == .rename ? "重命名" : "保存工作流"), isPresented: .init(get: { naming != nil }, set: { if !$0 { naming = nil } })) {
            TextField(T("名称"), text: $typed)
            Button(T("取消"), role: .cancel) {}
            Button(T("保存")) {
                if naming == .rename { core.act("rename_tab", ["id": tab.id.u64, "title": typed]) } else { save(as: typed) }
            }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.json, .image, .movie, .audio, .data]) { r in
            guard case .success(let url) = r, let own = Files.taken(url) else { return }
            core.act("import_workflow", ["path": own.path])
        }
        .sheet(item: $sharing) { Share(items: [$0]) }
    }

    private func save(as name: String) {
        core.act("save", ["name": name])
        Touch.done()
    }

    private var menu: some View {
        Menu {
            Section {
                ForEach(Array(core.tabs.all.list.enumerated()), id: \.element.id.u64) { _, t in
                    Button { core.act("tab", ["id": t.id.u64]) } label: {
                        Label { Text(t.title.text) } icon: { if t.id.u64 == core.tabs.on.u64 { Image(systemName: "checkmark") } else if t.runs.yes { Image(systemName: "play.circle") } }
                    }
                }
                Button(T("新工作流"), systemImage: "plus") { core.act("new_tab") }
                Button(T("插件商店"), systemImage: "puzzlepiece.extension") {
                    Desk.shared.panel = nil
                    core.act("plugins.open", ["id": core.app.open.u64])
                }
            }
            Section {
                Button(T("保存"), systemImage: "square.and.arrow.down") {
                    let r = core.act("save")
                    if r.exists { ask(.save, r.name.text) } else { Touch.done() }
                }
                Button(T("另存为…"), systemImage: "square.and.arrow.down.on.square") { ask(.save, tab.title.text) }
                Button(T("重命名"), systemImage: "pencil") { ask(.rename, tab.title.text) }
            }
            Section {
                Button(T("导入…"), systemImage: "tray.and.arrow.down") { importing = true }
                Button(T("分享…"), systemImage: "square.and.arrow.up") { sharing = core.ask("export").url }
            }
            Section {
                Button(T("关闭工作流"), systemImage: "xmark") {
                    core.act("close_tab", ["id": tab.id.u64])
                    if core.tabs.all.list.isEmpty { Shell.shared.leaveCanvas() }
                }
                if core.openInstance.closed.int > 0 { Button(T("恢复关闭的工作流"), systemImage: "arrow.uturn.backward.circle") { core.act("reopen_tab") } }
            }
        } label: {
            HStack(spacing: 6) {
                Text(tab.title.text).font(.subheadline.weight(.semibold)).lineLimit(1).truncationMode(.middle)
                if tab.changed.yes { Circle().fill(P.sub).frame(width: 5, height: 5).accessibilityLabel(T("未保存")) }
                Image(systemName: "chevron.down").font(.caption2.weight(.bold)).foregroundStyle(P.dim)
            }
            .foregroundStyle(P.text).padding(.horizontal, 14).frame(maxWidth: .infinity).frame(height: 44).contentShape(.capsule)
        }
        .glassEffect(.regular.interactive(), in: .capsule).accessibilityIdentifier("workflow")
    }

    private func ask(_ what: Naming, _ start: String) {
        typed = start
        naming = what
    }
}

/// Said over the canvas while the backend is not there: what is wrong, and what can be done about it.
struct LinkLine: View {
    @State private var core = Core.shared
    var body: some View {
        if ["down", "setup"].contains(core.link.how.text) {
            Button { Shell.shared.log = true } label: {
                HStack(spacing: 8) {
                    Circle().fill(core.link.how.string == "down" ? P.red : P.amber).frame(width: 7, height: 7)
                    Text(core.link.words.text).lineLimit(2).frame(maxWidth: .infinity, alignment: .leading)
                    Image(systemName: "chevron.right").font(.caption2).foregroundStyle(P.dim)
                }
                .font(.footnote).foregroundStyle(P.text).padding(.horizontal, 14).padding(.vertical, 10)
            }
            .buttonStyle(.plain).glassEffect(.regular.interactive(), in: .rect(cornerRadius: 16)).accessibilityIdentifier("link")
        }
    }
}

/// The subgraphs opened on the way in: a tap goes back to one.
struct Trail: View {
    @State private var core = Core.shared
    var body: some View {
        let packs = core.canvas.trail.list
        if !packs.isEmpty {
            ScrollView(.horizontal) {
                HStack(spacing: 4) {
                    crumb(T("工作流"), 0)
                    ForEach(packs, id: \.id.u64) { p in
                        Image(systemName: "chevron.right").font(.caption2).foregroundStyle(P.dim)
                        crumb(p.name.text, p.id.u64)
                    }
                }
                .padding(.horizontal, 6)
            }
            .scrollIndicators(.hidden).fixedSize(horizontal: false, vertical: true).glassEffect(.regular, in: .capsule).frame(maxWidth: .infinity, alignment: .leading)
        }
    }
    private func crumb(_ name: String, _ id: UInt64) -> some View {
        Button(name) {
            core.act("leave", ["to": id])
            CanvasView.shared.showAll()
        }
        .buttonStyle(.plain).font(.footnote.weight(.medium)).lineLimit(1).padding(.horizontal, 8).frame(height: 38)
    }
}

/// Along the foot, under the thumb: a node, the whole in sight, the queue, Run.
struct BottomBar: View {
    @State private var core = Core.shared
    @State private var desk = Desk.shared
    @State private var several = false

    var body: some View {
        let going = core.queue.runs.list.count + core.queue.waits.list.count
        HStack(spacing: 8) {
            Round(icon: "plus", name: "添加节点") { desk.panel = .add(at: nil, wire: false) }.glassEffect(.regular.interactive(), in: .circle).accessibilityIdentifier("add")
            HStack(spacing: 0) {
                Round(icon: "arrow.up.left.and.arrow.down.right", name: "适应窗口", on: !core.canvas.empty.yes) { CanvasView.shared.showAll() }
                Round(icon: "checkmark.circle", name: "选择多个", on: !core.canvas.empty.yes) { desk.many = true }
            }
            .glassEffect(.regular.interactive(), in: .capsule)
            Spacer(minLength: 0)
            Button { desk.panel = .queue } label: {
                HStack(spacing: 6) {
                    Image(systemName: "list.bullet").font(.system(size: 17, weight: .medium))
                    if going > 0 { Text("\(going)").font(.subheadline.monospacedDigit().weight(.semibold)) }
                }
                .foregroundStyle(P.text).padding(.horizontal, going > 0 ? 14 : 0).frame(minWidth: 44, minHeight: 44).contentShape(.capsule)
            }
            .buttonStyle(.plain).glassEffect(.regular.interactive(), in: .capsule).accessibilityLabel(T("任务队列")).accessibilityIdentifier("queue")
            RunButton()
        }
    }
}

/// Run: a tap runs the workflow, a hold says how often.
struct RunButton: View {
    @State private var core = Core.shared
    var small = false

    var body: some View {
        let n = core.canvas.batch.int
        Menu {
            Picker(T("批量"), selection: .init(get: { n }, set: { core.act("batch", ["n": $0]) })) {
                ForEach([1, 2, 4, 8, 16], id: \.self) { Text("× \($0)").tag($0) }
                if ![1, 2, 4, 8, 16].contains(n) { Text("× \(n)").tag(n) }
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "play.fill").font(.system(size: small ? 12 : 14))
                Text(T("运行")).font(small ? .footnote.weight(.semibold) : .subheadline.weight(.semibold))
                if n > 1 { Text("×\(n)").font(.footnote.monospacedDigit().weight(.semibold)).opacity(0.7) }
            }
            .foregroundStyle(P.onSolid).padding(.horizontal, small ? 13 : 18).frame(height: small ? 34 : 44).background(P.solid, in: .capsule)
        } primaryAction: {
            Touch.held()
            core.act("run")
            Desk.shared.seen = core.queue.over[0].ended.u64
        }
        .accessibilityIdentifier("run")
    }
}

/// How the run goes, or what came of it, over the bar: the queue folded. A tap opens it, or what was made.
struct RunStrip: View {
    static var shown: Bool {
        let q = Core.shared.queue
        return q.runs[0].exists || q.over[0].exists && q.over[0].ended.u64 > Desk.shared.seen && !q.over[0].stopped.yes
    }

    @State private var core = Core.shared
    @State private var desk = Desk.shared

    var body: some View {
        let run = core.queue.runs[0], last = core.queue.over[0]
        Group {
            if run.exists {
                strip {
                    ZStack {
                        if run.pic.exists { JobPicture(job: run.pic, side: 40) } else { ProgressView().controlSize(.small).tint(P.eye) }
                    }
                    .frame(width: 40, height: 40).background(P.well).clipShape(.rect(cornerRadius: 9))
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 6) {
                            Text(run.node.text).lineLimit(1).foregroundStyle(P.eye)
                            Spacer(minLength: 4)
                            if run.step.exists { Text("\(run.step[0].int)/\(run.step[1].int)").foregroundStyle(P.sub) }
                            Clock(since: run.since.number ?? 0)
                        }
                        .font(.footnote.monospacedDigit())
                        ProgressView(value: run.part.number ?? 0).tint(P.eye).animation(.linear(duration: 0.2), value: run.part.number)
                    }
                } tap: { desk.panel = .queue }
            } else if last.exists, last.ended.u64 > desk.seen, !last.stopped.yes {
                let made = last.made.list.compactMap { m in m.file.string.map { Shown(path: $0, kind: m.kind.text) } }
                strip {
                    if let first = made.first { Thumb(path: first.path, kind: first.kind, side: 44).frame(width: 40, height: 40).background(P.well).clipShape(.rect(cornerRadius: 9)) }
                    Text(last.words.text).font(.footnote).lineLimit(2).foregroundStyle(last.ok.yes ? P.text : P.red).frame(maxWidth: .infinity, alignment: .leading)
                    Button { desk.seen = last.ended.u64 } label: { Image(systemName: "xmark").font(.caption.weight(.semibold)).foregroundStyle(P.dim).frame(width: 34, height: 40) }.buttonStyle(.plain).accessibilityLabel(T("关闭"))
                } tap: {
                    desk.seen = last.ended.u64
                    if made.isEmpty { desk.panel = .queue } else { desk.viewing = Viewing(files: made) }
                }
            }
        }
        .animation(.snappy(duration: 0.25), value: run.no.int * 2 + (run.exists ? 1 : 0))
    }

    private func strip(@ViewBuilder _ content: () -> some View, tap: @escaping () -> Void) -> some View {
        HStack(spacing: 10, content: content)
            .padding(8).frame(maxWidth: 460).contentShape(.rect).onTapGesture(perform: tap)
            .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 18)).transition(.move(edge: .bottom).combined(with: .opacity)).accessibilityElement(children: .contain).accessibilityIdentifier("strip")
    }
}

/// `1:05` since a second of the clock.
struct Clock: View {
    let since: Double
    var body: some View {
        TimelineView(.periodic(from: Date(timeIntervalSince1970: since), by: 1)) { t in
            let s = max(Int(t.date.timeIntervalSince1970 - since), 0)
            Text(s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60) : String(format: "%d:%02d", s / 60, s % 60)).foregroundStyle(P.dim)
        }
    }
}

/// A slot was tapped: its wire waits for the other end.
struct WaitsBar: View {
    @State private var core = Core.shared
    var body: some View {
        let w = core.canvas.waits
        HStack(spacing: 10) {
            Dot(color: w.color.text, size: 12)
            VStack(alignment: .leading, spacing: 1) {
                Text(w.title.text + " · " + w.slot.text).font(.footnote.weight(.semibold)).lineLimit(1)
                Text(T(w.out.yes ? "点要接到的接口或节点" : "点从哪里接过来")).font(.caption).foregroundStyle(P.sub)
            }
            Spacer(minLength: 0)
            Button(T("新节点"), systemImage: "plus") { Desk.shared.panel = .add(at: nil, wire: true) }.font(.footnote.weight(.semibold)).buttonStyle(.plain).padding(.horizontal, 12).frame(height: 36).background(P.raise, in: .capsule)
            Round(icon: "xmark", name: "取消") { core.act("forget") }
        }
        .padding(.leading, 14).padding(.trailing, 4).padding(.vertical, 6).glassEffect(.regular, in: .capsule).accessibilityIdentifier("waits")
    }
}

/// While several things are being chosen: what can be done with all of them.
struct ManyBar: View {
    @State private var core = Core.shared
    @State private var desk = Desk.shared
    @State private var gap = 0.0
    @State private var tidying = false

    private static let ways: [(String, String, String)] = [
        ("left", "align.horizontal.left", "左对齐"), ("center", "align.horizontal.center", "水平居中"), ("right", "align.horizontal.right", "右对齐"), ("top", "align.vertical.top", "顶部对齐"), ("middle", "align.vertical.center", "垂直居中"),
        ("bottom", "align.vertical.bottom", "底部对齐"), ("spread_x", "distribute.horizontal.center", "水平分布"), ("spread_y", "distribute.vertical.center", "垂直分布"), ("width", "arrow.left.and.right", "统一宽度"), ("height", "arrow.up.and.down", "统一高度"),
    ]

    var body: some View {
        let c = core.canvas.chosen
        let ids = c.ids.list.map(\.u64)
        VStack(spacing: 8) {
            if tidying {
                HStack(spacing: 12) {
                    Text(T("间距")).font(.footnote).foregroundStyle(P.sub)
                    Slider(value: $gap, in: 0...200) { on in if !on { core.act("saved") } }.onChange(of: gap) { core.act("tidy", ["gap": gap.rounded()]) }
                    Text("\(Int(gap))").font(.footnote.monospacedDigit()).frame(width: 34)
                }
                .padding(.horizontal, 16).frame(height: 44).glassEffect(.regular, in: .capsule)
            }
            HStack(spacing: 0) {
                Text(ids.isEmpty ? T("点选或框选") : T("已选 {} 个", ids.count)).font(.footnote).foregroundStyle(P.sub).padding(.leading, 14)
                Spacer(minLength: 4)
                Round(icon: "square.grid.2x2", name: "整理", on: c.tidy.exists) {
                    gap = c.tidy.number ?? 40
                    tidying.toggle()
                    if tidying { core.act("tidy", ["gap": gap]) }
                }
                Menu {
                    let can = Set(c.align.strings)
                    ForEach(Self.ways.filter { can.contains($0.0) }, id: \.0) { w in Button(T(w.2), systemImage: w.1) { core.act("align", ["how": w.0]) } }
                } label: { Image(systemName: "align.horizontal.left").font(.system(size: 17, weight: .medium)).frame(width: 44, height: 44) }
                    .foregroundStyle(c.align.list.isEmpty ? P.dim.opacity(0.5) : P.text).disabled(c.align.list.isEmpty).accessibilityLabel(T("对齐"))
                Round(icon: "trash", name: "删除", on: !ids.isEmpty) { core.act("remove", ["ids": ids]) }
                MenuButton(on: !ids.isEmpty) { NodeMenu.of(ids) + [UIAction(title: T("全选"), image: UIImage(systemName: "checklist")) { _ in core.act("select_all") }] }.frame(width: 44, height: 44)
                Button(T("完成")) { done() }.font(.subheadline.weight(.semibold)).foregroundStyle(P.text).padding(.horizontal, 14).frame(height: 44).accessibilityIdentifier("chosen")
            }
            .glassEffect(.regular, in: .capsule)
        }
    }

    private func done() {
        desk.many = false
        core.act("select", ["ids": []])
    }
}

/// A button that opens a menu. (SwiftUI's own: one of UIKit's, within a sheet, hides the sheet for as long as it is open.)
struct MenuButton: View {
    var on = true
    var icon = "ellipsis"
    let items: () -> [UIMenuElement]

    var body: some View {
        Menu { MenuItems(all: items()) } label: { Image(systemName: icon).font(.system(size: 17, weight: .medium)).foregroundStyle(on ? P.text : P.dim.opacity(0.5)).frame(width: 44, height: 44).contentShape(.rect) }
            .menuOrder(.fixed).disabled(!on).accessibilityLabel(T("更多"))
    }
}

/// The elements of a menu as SwiftUI has them: what is held on the canvas shows the same ones by UIKit.
struct MenuItems: View {
    let all: [UIMenuElement]
    var body: some View {
        ForEach(Array(all.enumerated()), id: \.offset) { _, e in
            if let m = e as? UIMenu {
                Section { AnyView(MenuItems(all: m.children)) }
            } else if let a = e as? UIAction {
                Button(role: a.attributes.contains(.destructive) ? .destructive : nil) { a.performWithSender(nil, target: nil) } label: {
                    Label { Text(a.title) } icon: { if let i = a.image { Image(uiImage: i) } }
                }
                .disabled(a.attributes.contains(.disabled))
            }
        }
    }
}
