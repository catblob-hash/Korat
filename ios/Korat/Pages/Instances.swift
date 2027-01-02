import SwiftUI

struct InstancesPage: View {
    @State private var core = Core.shared
    @State private var shell = Shell.shared
    @State private var making = false
    @State private var deleting: J?

    var body: some View {
        NavigationStack(path: $shell.instances) {
            List {
                ForEach(core.instances.list, id: \.id.u64) { i in
                    NavigationLink(value: i.id.u64) { InstanceRow(i: i) }
                        .listRowBackground(P.ground).listRowSeparator(.hidden).listRowInsets(EdgeInsets(top: 0, leading: 16, bottom: 0, trailing: 16))
                        .overlay(alignment: .bottom) { FadeLine() }
                        .swipeActions { Button(T("删除"), systemImage: "trash", role: .destructive) { deleting = i }.tint(.red) }
                        .swipeActions(edge: .leading) {
                            if i.open.yes { Button(T("关闭"), systemImage: "power") { core.act("close") }.tint(.red) } else { Button(T("打开"), systemImage: "arrow.right") { shell.enter(i.id.u64) } }
                        }
                        .accessibilityIdentifier("instance-\(i.name.text)")
                }
                .onMove { from, to in
                    guard let f = from.first else { return }
                    core.act("move_instance", ["id": core.instances.list[f].id.u64, "to": to > f ? to - 1 : to])
                }
            }
            .listStyle(.plain).environment(\.defaultMinListRowHeight, 64).page()
            .overlay { if core.instances.list.isEmpty { Button(T("新建实例")) { making = true }.buttonStyle(.solid) } }
            .navigationTitle(T("实例"))
            .toolbar { ToolbarItem(placement: .primaryAction) { Button(T("新建实例"), systemImage: "plus") { making = true }.accessibilityIdentifier("new-instance") } }
            .navigationDestination(for: UInt64.self) { InstancePage(id: $0) }
        }
        .sheet(isPresented: $making) { NewInstance() }
        .modifier(Deletes(what: $deleting))
    }
}

/// Asks before an instance is deleted, and says what goes with it.
struct Deletes: ViewModifier {
    @Binding var what: J?
    var after: () -> Void = {}
    func body(content: Content) -> some View {
        content.confirmationDialog(what?.name.text ?? "", isPresented: .init(get: { what != nil }, set: { if !$0 { what = nil } }), titleVisibility: .visible, presenting: what) { i in
            Button(T("删除"), role: .destructive) {
                Core.shared.act("delete_instance", ["id": i.id.u64])
                after()
            }
        } message: { i in Text(T(i.mode.string == "none" ? "删除这个实例、它的插件和工作流？模型文件保留。" : "停止并删除那台机器上的实例和服务端，以及这里的工作流？模型文件保留。")) }
    }
}

private struct InstanceRow: View {
    let i: J
    @State private var core = Core.shared
    var body: some View {
        HStack(spacing: 12) {
            Light(instance: i)
            VStack(alignment: .leading, spacing: 2) {
                Text(i.name.text).font(.body.weight(.medium)).lineLimit(1)
                Text(i.machine.text).font(.caption).foregroundStyle(P.dim).lineLimit(1)
            }
            Spacer(minLength: 8)
            if i.open.yes, core.runs { ProgressView().controlSize(.small).tint(P.eye) }
        }
        .padding(.vertical, 12)
    }
}

/// An instance: its workflows first, as that is what one comes for, then what it is.
struct InstancePage: View {
    let id: UInt64
    @State private var core = Core.shared
    @State private var shell = Shell.shared
    @State private var details = false
    @State private var deleting: J?
    @Environment(\.dismiss) private var dismiss

    private var i: J { core.instances.list.first { $0.id.u64 == id } ?? .none }

    var body: some View {
        ScrollView {
            LazyVStack(spacing: 0) {
                if i.open.yes, ["down", "setup"].contains(core.link.how.text) {
                    Button { shell.log = true } label: {
                        HStack(spacing: 8) {
                            Light(instance: i)
                            Text(core.link.words.text).font(.footnote).multilineTextAlignment(.leading)
                            Spacer(minLength: 0)
                            Image(systemName: "chevron.right").font(.caption2).foregroundStyle(P.dim)
                        }
                        .padding(14).background(P.card, in: .rect(cornerRadius: 14))
                    }
                    .buttonStyle(.plain).padding(.horizontal, 16).padding(.top, 8)
                }
                GroupName(T("工作流")) {
                    Button(T("新工作流"), systemImage: "plus") {
                        shell.enter(id)
                        core.act("new_tab")
                    }
                    .labelStyle(.iconOnly).buttonStyle(.plain).frame(width: 40, height: 36)
                }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 158), spacing: 10)], spacing: 10) {
                    ForEach(i.tabs.list, id: \.id.u64) { t in
                        Button { shell.enter(id, tab: t.id.u64) } label: { WorkflowCard(title: t.title.text, thumb: ["instance": id, "tab": t.id.u64]) }.buttonStyle(.plain).accessibilityIdentifier("tab-\(t.title.text)")
                    }
                }
                .padding(.horizontal, 16)
                GroupName(T("这个实例")).padding(.top, 10)
                facts
            }
            .padding(.bottom, 32)
        }
        .page().navigationTitle(i.name.text).navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                if i.open.yes { Button(T("关闭"), systemImage: "power") { core.act("close") }.tint(P.red).accessibilityIdentifier("power") } else { Button(T("打开")) { shell.enter(id) }.accessibilityIdentifier("open") }
                Menu(T("更多"), systemImage: "ellipsis") {
                    Button(T("插件商店"), systemImage: "puzzlepiece.extension") { core.act("plugins.open", ["id": id]) }
                    Button(T("详情"), systemImage: "slider.horizontal.3") { details = true }
                    Button(T("删除"), systemImage: "trash", role: .destructive) { deleting = i }
                }
            }
        }
        .sheet(isPresented: $details) { DetailsSheet(id: id) }
        .modifier(Deletes(what: $deleting) { dismiss() })
        .onChange(of: i.exists) { if !i.exists { dismiss() } }
    }

    @ViewBuilder private var facts: some View {
        fact(T("机器"), i.machine.text)
        if i.mode.string != "none" {
            fact(T("实例名"), i.own.text)
            fact(T("安装位置"), i.home.text.isEmpty ? "~/.korat" : i.home.text)
            if i.open.yes, let v = core.link.version.string, !v.isEmpty { fact(T("服务端"), v) }
            ForEach(i.dirs.strings, id: \.self) { fact(T("模型目录"), $0) }
        }
        if !i.options.list.isEmpty { fact(T("启动参数"), i.options.strings.joined(separator: "\n")) }
    }

    private func fact(_ name: String, _ what: String) -> some View {
        VStack(spacing: 0) {
            Line(name) { Text(what).multilineTextAlignment(.trailing).textSelection(.enabled) }
            FadeLine(inset: 16)
        }
    }
}

/// A workflow from afar: its nodes as blocks.
struct WorkflowCard: View {
    let title: String
    let thumb: [String: Any]
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Blocks(thumb: thumb).frame(height: 84)
            Text(title).font(.footnote).lineLimit(1).foregroundStyle(P.sub)
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading).background(P.card, in: .rect(cornerRadius: 14))
    }
}

struct Blocks: View {
    let thumb: [String: Any]
    @State private var core = Core.shared
    var body: some View {
        let m = core.ask("thumb", thumb)
        let whole = CGSize(width: m.size[0].number ?? 1, height: m.size[1].number ?? 1)
        let all = m.all.list.map { b in CGRect(x: b[0].number ?? 0, y: b[1].number ?? 0, width: b[2].number ?? 0, height: b[3].number ?? 0) }
        let at = m.at.exists ? m.at.int : -1
        // (drawn on whichever thread SwiftUI draws on)
        Canvas { @Sendable c, size in
            let k = min(size.width / max(whole.width, 0.001), size.height / max(whole.height, 0.001))
            for (i, b) in all.enumerated() {
                let r = CGRect(x: b.minX * k, y: (size.height - whole.height * k) / 2 + b.minY * k, width: max(b.width * k, 2), height: max(b.height * k, 2))
                c.fill(Path(roundedRect: r, cornerRadius: min(3, r.height * 0.4)), with: .color(at == i ? P.eye : P.block))
            }
        }
        .accessibilityHidden(true)
    }
}
