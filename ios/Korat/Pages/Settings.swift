import SwiftUI
import UniformTypeIdentifiers

enum SettingsPage: Hashable { case providers, provider(String), keys, about }

struct SettingsRoot: View {
    @State private var core = Core.shared
    @State private var shell = Shell.shared

    var body: some View {
        NavigationStack(path: $shell.settings) {
            ScrollView {
                VStack(spacing: 0) {
                    GroupName(T("外观"))
                    choice("主题", [("system", "跟随系统"), ("light", "浅色"), ("dark", "深色")], core.app.theme.text) { core.act("theme", ["to": $0]) }
                    FadeLine(inset: 16)
                    choice("语言", [("", "跟随系统"), ("zh", "中文"), ("en", "English")], core.app.lang.text) { core.act("lang", ["to": $0]) }
                    GroupName(T("画布")).padding(.top, 10)
                    Toggle(isOn: .init(get: { core.app.snap.yes }, set: { core.act("snap", ["on": $0]) })) { Text(T("网格吸附")).foregroundStyle(P.sub) }.font(.subheadline).tint(P.dim).padding(.horizontal, 16).frame(minHeight: 46)
                    GroupName(T("连接")).padding(.top, 10)
                    link(.providers, "多媒体 API", "key")
                    FadeLine(inset: 16)
                    link(.keys, "SSH 密钥", "lock")
                    GroupName("Korat").padding(.top, 10)
                    link(.about, "关于", "info.circle")
                }
                .padding(.bottom, 24)
            }
            .page().navigationTitle(T("设置"))
            .navigationDestination(for: SettingsPage.self) { p in
                switch p {
                case .providers: Providers()
                case .provider(let id): ProviderPage(id: id)
                case .keys: SshKeys()
                case .about: About()
                }
            }
        }
    }

    private func choice(_ name: String, _ of: [(String, String)], _ now: String, _ set: @escaping @MainActor @Sendable (String) -> Void) -> some View {
        Line(T(name)) { Choice(name: T(name), all: of.map { ($0.0, T($0.1)) }, now: now, set: set) }
    }

    private func link(_ to: SettingsPage, _ name: String, _ icon: String) -> some View {
        NavigationLink(value: to) { Line(T(name)) { Image(systemName: "chevron.right").font(.caption2.weight(.semibold)).foregroundStyle(P.dim) }.contentShape(.rect) }.buttonStyle(.plain)
    }
}

private struct About: View {
    @State private var core = Core.shared
    var body: some View {
        ScrollView {
            VStack(spacing: 0) {
                Line(T("版本")) { Text(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "") }
                FadeLine(inset: 16)
                Line(T("核心")) { Text(core.app.version.text) }
                FadeLine(inset: 16)
                Line(T("许可")) { Text("GPL-3.0-or-later") }
                FadeLine(inset: 16)
                Button { UIApplication.shared.open(URL(string: "https://getkorat.com")!) } label: { Line(T("网站")) { Label("getkorat.com", systemImage: "arrow.up.right").labelStyle(.titleOnly) }.contentShape(.rect) }.buttonStyle(.plain)
            }
        }
        .page().navigationTitle(T("关于")).navigationBarTitleDisplayMode(.inline)
    }
}

/// The keys the app logs in to machines with: its own, whose public half goes there, and those brought along.
private struct SshKeys: View {
    @State private var core = Core.shared
    @State private var mine = ""
    @State private var own: [String] = []
    @State private var adding = false

    var body: some View {
        ScrollView {
            VStack(spacing: 0) {
                GroupName(T("这台手机的公钥")) {
                    Button(T("复制"), systemImage: "doc.on.doc") {
                        UIPasteboard.general.string = mine
                        core.say(T("公钥已复制"))
                    }
                    .labelStyle(.iconOnly).buttonStyle(.plain).frame(width: 40, height: 36)
                }
                Text(mine).font(.caption.monospaced()).foregroundStyle(P.sub).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(12).well().padding(.horizontal, 16)
                GroupName(T("导入的私钥")) { Button(T("导入"), systemImage: "plus") { adding = true }.labelStyle(.iconOnly).buttonStyle(.plain).frame(width: 40, height: 36) }.padding(.top, 10)
                ForEach(own, id: \.self) { n in
                    HStack {
                        Text(n).font(.subheadline)
                        Spacer()
                        Round(icon: "xmark", name: "移除") {
                            core.act("drop_ssh_key", ["name": n])
                            read()
                        }
                    }
                    .padding(.leading, 16).padding(.trailing, 6)
                    FadeLine(inset: 16)
                }
            }
        }
        .page().navigationTitle(T("SSH 密钥")).navigationBarTitleDisplayMode(.inline)
        .onAppear(perform: read)
        .sheet(isPresented: $adding, onDismiss: read) { AddSshKey() }
    }
    private func read() {
        let k = core.ask("ssh_keys")
        (mine, own) = (k.mine.text, k.own.strings)
    }
}

private struct AddSshKey: View {
    @State private var name = ""
    @State private var text = ""
    @State private var passphrase = ""
    @State private var picking = false
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 10) {
                    TextField(T("名称"), text: $name).padding(12).well()
                    TextField(T("私钥"), text: $text, axis: .vertical).lineLimit(5...10).font(.caption.monospaced()).autocorrectionDisabled().textInputAutocapitalization(.never).padding(12).well().privacySensitive()
                    SecureField(T("口令（没有就不填）"), text: $passphrase).padding(12).well()
                    Button(T("从文件导入"), systemImage: "folder") { picking = true }.font(.footnote.weight(.semibold)).buttonStyle(.plain).frame(height: 40)
                }
                .padding(16)
            }
            .page().navigationTitle(T("导入私钥")).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button(T("取消")) { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button(T("导入")) { if Core.shared.act("add_ssh_key", ["name": name.isEmpty ? T("密钥") : name, "text": text, "passphrase": passphrase]).exists { dismiss() } }.disabled(text.isEmpty) }
            }
            .fileImporter(isPresented: $picking, allowedContentTypes: [.data, .text]) { r in
                guard case .success(let u) = r else { return }
                let lent = u.startAccessingSecurityScopedResource()
                defer { if lent { u.stopAccessingSecurityScopedResource() } }
                text = (try? String(contentsOf: u, encoding: .utf8)) ?? ""
                if name.isEmpty { name = u.lastPathComponent }
            }
        }
        .notices()
    }
}

// MARK: the providers of media models

struct Providers: View {
    @State private var core = Core.shared
    @State private var making = false
    @State private var q = ""
    var body: some View {
        let all = core.providers.list.filter { q.isEmpty || $0.name.text.localizedCaseInsensitiveContains(q) }
        List {
            ForEach(all, id: \.id.text) { p in
                NavigationLink(value: SettingsPage.provider(p.id.text)) {
                    HStack(spacing: 12) {
                        Text(String(p.name.text.prefix(1)).uppercased()).font(.footnote.weight(.semibold)).foregroundStyle(P.sub).frame(width: 30, height: 30).background(P.raise, in: .rect(cornerRadius: 8))
                        Text(p.name.text).foregroundStyle(p.on.yes ? P.text : P.sub)
                        Spacer()
                        if p.on.yes { Circle().fill(P.eye).frame(width: 7, height: 7).accessibilityLabel(T("已启用")) }
                    }
                    .font(.subheadline).frame(minHeight: 44)
                }
                .listRowBackground(P.ground).listRowSeparator(.hidden).overlay(alignment: .bottom) { FadeLine() }
            }
            .onMove { from, to in
                guard q.isEmpty, let f = from.first else { return }
                core.act("api.move", ["of": all[f].id.text, "to": to > f ? to - 1 : to])
            }
        }
        .listStyle(.plain).page().navigationTitle(T("多媒体 API")).navigationBarTitleDisplayMode(.inline).searchable(text: $q, prompt: T("搜索"))
        .toolbar { ToolbarItem(placement: .primaryAction) { Button(T("自定义提供商"), systemImage: "plus") { making = true } } }
        .onAppear { core.act("api.watch", ["of": ""]) }
        .sheet(isPresented: $making) { OwnProvider(of: nil) }
    }
}

struct ProviderPage: View {
    let id: String
    @State private var core = Core.shared
    @State private var key: KeyDraft?
    @State private var listing = false
    @State private var picking = false
    @State private var naming: J?
    @State private var typed = ""
    @State private var setting = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let p = core.provider.id.string == id ? core.provider : .none
        ScrollView {
            LazyVStack(spacing: 0) {
                if !p.cred.list.isEmpty {
                    GroupName(T("密钥")) { add("添加密钥") { key = KeyDraft() } }
                    ForEach(p.keys.list, id: \.id.text) { k in
                        Button { key = KeyDraft(k) } label: { keyRow(p, k) }.buttonStyle(.plain)
                        FadeLine(inset: 16)
                    }
                    if let u = p.console.string.flatMap(URL.init(string:)) { Button { UIApplication.shared.open(u) } label: { Label(T("获取密钥"), systemImage: "arrow.up.right").font(.footnote).foregroundStyle(P.sub).frame(maxWidth: .infinity, minHeight: 42, alignment: .leading).padding(.horizontal, 16) }.buttonStyle(.plain) }
                }
                if !p.options.list.isEmpty {
                    GroupName(T("选项")).padding(.top, 10)
                    ForEach(p.options.list, id: \.key.text) { o in
                        ProviderOption(of: id, o: o)
                        FadeLine(inset: 16)
                    }
                }
                if p.whole.yes || p.picks.yes {
                    GroupName(T("多媒体模型")) {
                        if p.lists.yes { add("拉取模型", "arrow.clockwise") { listing = true; core.act("api.ask", ["of": id]) } }
                        if p.picks.yes { add("选择模型") { picking = true } }
                    }
                    .padding(.top, 10)
                    ForEach(p.models.list, id: \.key.text) { m in
                        ModelLine(m: m).contentShape(.rect)
                            .contextMenu {
                                if !p.whole.yes {
                                    Button(T("编辑模型 ID"), systemImage: "pencil") { (naming, typed) = (m, m.id.text) }
                                    Button(T("移除"), systemImage: "xmark", role: .destructive) { core.act("api.keep", ["of": id, "keys": [m.key.text], "on": false]) }
                                }
                            }
                        FadeLine(inset: 16)
                    }
                    if p.models.list.isEmpty { Text(T("还没有模型")).font(.footnote).foregroundStyle(P.dim).padding(16) }
                }
            }
            .padding(.bottom, 24)
        }
        .page().navigationTitle(p.name.text).navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                if p.own.yes { Button(T("提供商设置"), systemImage: "slider.horizontal.3") { setting = true } }
                Toggle(T("启用"), isOn: .init(get: { p.on.yes }, set: { core.act("api.turn", ["of": id, "on": $0]) })).toggleStyle(.switch).tint(P.dim).labelsHidden()
            }
        }
        .onAppear { core.act("api.watch", ["of": id]) }
        .onDisappear { core.act("api.hide_keys") }
        .onChange(of: p.error.text) { if let e = p.error.string { core.say(e, error: true) } }
        .sheet(item: $key) { KeySheet(of: p, draft: $0) }
        .sheet(isPresented: $listing) { Listed(id: id) }
        .sheet(isPresented: $picking) { Picks(id: id, strange: nil) }
        .sheet(isPresented: $setting) { OwnProvider(of: id) { dismiss() } }
        .alert(T("模型 ID"), isPresented: .init(get: { naming != nil }, set: { if !$0 { naming = nil } })) {
            TextField(naming?.usual.text ?? "", text: $typed).textInputAutocapitalization(.never)
            Button(T("取消"), role: .cancel) {}
            Button(T("保存")) { if let n = naming { core.act("api.call", ["of": id, "key": n.key.text, "id": typed]) } }
        }
    }

    private func add(_ name: String, _ icon: String = "plus", _ act: @escaping () -> Void) -> some View { Button(T(name), systemImage: icon, action: act).labelStyle(.iconOnly).buttonStyle(.plain).frame(width: 40, height: 36) }

    private func keyRow(_ p: J, _ k: J) -> some View {
        HStack(spacing: 10) {
            Text(k.name.text)
            if let r = p.regions.list.first(where: { $0.base == k.region }) { Text(r.name.text).foregroundStyle(P.sub) }
            Spacer()
            Text(k.filled.yes ? "••••••••" : T("未填写密钥")).foregroundStyle(P.dim)
            Image(systemName: "chevron.right").font(.caption2.weight(.semibold)).foregroundStyle(P.dim)
        }
        .font(.subheadline).padding(.horizontal, 16).frame(minHeight: 48).contentShape(.rect)
    }
}

private struct ModelLine: View {
    let m: J
    var body: some View {
        HStack(spacing: 10) {
            NodeIcon(name: m.makes.text, size: 16).foregroundStyle(P.dim)
            VStack(alignment: .leading, spacing: 2) {
                Text(m.title.text).font(.subheadline).foregroundStyle(m.can.yes ? P.text : P.red)
                Text(m.id.text.isEmpty ? m.usual.text : m.id.text).font(.caption2.monospaced()).foregroundStyle(P.dim).lineLimit(1)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 16).frame(minHeight: 50)
    }
}

private struct ProviderOption: View {
    let of: String
    let o: J
    @State private var typed = ""
    @FocusState private var on: Bool
    private func set(_ v: Any) { Core.shared.act("api.option", ["of": of, "at": o.at.text, "key": o.key.text, "value": v]) }
    var body: some View {
        switch o.kind.string {
        case "toggle": Toggle(isOn: .init(get: { o.value.yes }, set: { set($0) })) { name }.font(.subheadline).tint(P.dim).padding(.horizontal, 16).frame(minHeight: 46)
        case "choice":
            Line(o.name.text) {
                let all = o.of.list
                Choice(name: o.name.text, all: all.indices.map { ($0, all[$0].label.text) }, now: all.firstIndex { $0.value == o.value } ?? 0) { set(all[$0].value.raw ?? NSNull()) }
            }
        default:
            Line(o.name.text) { TextField("", text: $typed).focused($on).multilineTextAlignment(.trailing).autocorrectionDisabled().textInputAutocapitalization(.never).submitLabel(.done) }
                .onAppear { typed = o.value.text }.onChange(of: on) { if !on { set(typed.trimmingCharacters(in: .whitespaces)) } }
        }
    }
    private var name: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(o.name.text).foregroundStyle(P.sub)
            if let t = o.tip.string, !t.isEmpty { Text(t).font(.caption).foregroundStyle(P.dim) }
        }
    }
}

struct KeyDraft: Identifiable {
    var id = ""
    var name = "", region = "", filled = false
    var plain: [String: String] = [:]
    init() {}
    init(_ k: J) { (id, name, region, filled, plain) = (k.id.text, k.name.text, k.region.text, k.filled.yes, k.plain.raw as? [String: String] ?? [:]) }
}

/// A key being added or set. What is stored is not shown until it is asked for, and only what is typed anew is changed.
private struct KeySheet: View {
    let of: J
    @State var draft: KeyDraft
    @State private var secret: [String: String] = [:]
    @State private var core = Core.shared
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let new = draft.id.isEmpty
        let shown = core.provider.keys.list.first { $0.id.string == draft.id }?.shown ?? .none
        NavigationStack {
            ScrollView {
                VStack(spacing: 0) {
                    Line(T("名称")) { TextField("", text: $draft.name).multilineTextAlignment(.trailing) }
                    FadeLine(inset: 16)
                    if of.regions.list.count > 1 {
                        Line(T("区域")) { Choice(name: T("区域"), all: of.regions.list.map { ($0.base.text, $0.name.text) }, now: draft.region) { draft.region = $0 } }
                        FadeLine(inset: 16)
                    }
                    ForEach(of.cred.list, id: \.key.text) { c in
                        VStack(alignment: .leading, spacing: 6) {
                            Text(c.label.text).font(.subheadline).foregroundStyle(P.sub)
                            if c.plain.yes {
                                field(TextField("", text: bind($draft.plain, c.key.text)))
                            } else {
                                field(SecureField(draft.filled ? "••••••••••••" : "", text: bind($secret, c.key.text)))
                                if let s = shown[c.key.text].string { Text(s).font(.caption.monospaced()).textSelection(.enabled).privacySensitive() }
                            }
                            if let t = c.tip.string, !t.isEmpty { Text(t).font(.caption).foregroundStyle(P.dim) }
                        }
                        .padding(.horizontal, 16).padding(.vertical, 8)
                    }
                    if !new {
                        HStack {
                            if draft.filled { Button(T(shown.exists ? "隐藏" : "显示"), systemImage: shown.exists ? "eye.slash" : "eye") { core.act("api.show_key", ["id": draft.id]) } }
                            Spacer()
                            Button(T("删除密钥"), systemImage: "trash", role: .destructive) {
                                core.act("api.drop_key", ["id": draft.id])
                                dismiss()
                            }
                            .tint(P.red)
                        }
                        .font(.footnote.weight(.semibold)).padding(16)
                    }
                }
            }
            .page().navigationTitle(T(new ? "添加密钥" : "编辑密钥")).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button(T("取消")) { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button(T("保存")) {
                        core.act("api.key", ["of": of.id.text, "id": draft.id, "name": draft.name, "region": draft.region, "plain": draft.plain, "typed": secret])
                        dismiss()
                    }
                    .disabled(new && secret.values.allSatisfy { $0.trimmingCharacters(in: .whitespaces).isEmpty })
                }
            }
        }
        .onDisappear { core.act("api.hide_keys") }
    }

    private func bind(_ d: Binding<[String: String]>, _ k: String) -> Binding<String> { .init(get: { d.wrappedValue[k] ?? "" }, set: { d.wrappedValue[k] = $0 }) }
    private func field(_ f: some View) -> some View { f.font(.subheadline.monospaced()).autocorrectionDisabled().textInputAutocapitalization(.never).keyboardType(.asciiCapable).padding(.horizontal, 12).frame(height: 44).well() }
}

/// What a provider lists, to keep some of.
private struct Listed: View {
    let id: String
    @State private var core = Core.shared
    @State private var q = ""
    @State private var naming: String?
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        let p = core.provider
        let found = p.found.list.filter { q.isEmpty || $0.title.text.localizedCaseInsensitiveContains(q) || $0.usual.text.localizedCaseInsensitiveContains(q) }
        NavigationStack {
            List {
                ForEach(found, id: \.key.text) { m in
                    Button { core.act("api.keep", ["of": id, "keys": [m.key.text], "on": !m.on.yes]) } label: { HStack { ModelLine(m: m); if m.on.yes { Image(systemName: "checkmark").font(.footnote.weight(.bold)) } } }.listRowBackground(P.ground).listRowInsets(EdgeInsets(top: 0, leading: 0, bottom: 0, trailing: 16)).listRowSeparatorTint(P.divider)
                }
                if !p.strange.list.isEmpty {
                    Section(T("未识别")) {
                        ForEach(p.strange.strings.filter { q.isEmpty || $0.localizedCaseInsensitiveContains(q) }, id: \.self) { s in
                            Button { naming = s } label: { HStack { Text(s).font(.footnote.monospaced()); Spacer(); Text(T("指定模型…")).font(.footnote).foregroundStyle(P.sub) } }.listRowBackground(P.ground).listRowSeparatorTint(P.divider)
                        }
                    }
                }
            }
            .listStyle(.plain).page().overlay { if p.asking.yes { ProgressView() } }
            .searchable(text: $q, prompt: T("搜索")).navigationTitle(T("拉取模型")).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button(T("完成")) { dismiss() } }
                if !found.isEmpty { ToolbarItem(placement: .cancellationAction) { Button(T("全选")) { core.act("api.keep", ["of": id, "keys": found.map(\.key.text), "on": !found.allSatisfy { $0.on.yes }]) } } }
            }
        }
        .notices().sheet(item: $naming) { Picks(id: id, strange: $0) }
    }
}

extension String: @retroactive Identifiable { public var id: String { self } }

/// The catalogue's models a provider can have, to pick from; or which of them one it lists is.
private struct Picks: View {
    let id: String
    let strange: String?
    @State private var core = Core.shared
    @State private var all: [J] = []
    @State private var q = ""
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        var seen = Set<String>()
        let groups = all.map(\.group.text).filter { seen.insert($0).inserted }
        NavigationStack {
            List {
                ForEach(groups, id: \.self) { g in
                    Section(g) {
                        ForEach(all.filter { $0.group.text == g }, id: \.key.text) { m in
                            Button { pick(m) } label: {
                                HStack(spacing: 10) {
                                    NodeIcon(name: m.makes.text, size: 16).foregroundStyle(P.dim)
                                    Text(m.title.text)
                                    Spacer()
                                    if strange == nil, m.on.yes { Image(systemName: "checkmark").font(.footnote.weight(.bold)) }
                                }
                                .font(.subheadline)
                            }
                            .listRowBackground(P.ground).listRowSeparatorTint(P.divider)
                        }
                    }
                }
            }
            .listStyle(.plain).page().searchable(text: $q, prompt: T("搜索")).navigationTitle(strange ?? T("选择模型")).navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button(T("完成")) { dismiss() } } }
        }
        .onChange(of: q, initial: true) { read() }
    }
    private func read() { all = core.ask("api.picks", ["of": id, "q": q, "strange": strange ?? ""]).list }
    private func pick(_ m: J) {
        if let strange {
            core.act("api.is", ["of": id, "id": strange, "key": m.key.text])
            return dismiss()
        }
        core.act("api.keep", ["of": id, "keys": [m.key.text], "on": !m.on.yes])
        read()
    }
}

/// A provider of the user's own: its name, its address, the format it speaks.
private struct OwnProvider: View {
    let of: String?
    var gone: () -> Void = {}
    @State private var core = Core.shared
    @State private var name = ""
    @State private var base = ""
    @State private var deleting = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let d = core.drafted
        NavigationStack {
            ScrollView {
                VStack(spacing: 0) {
                    Line(T("名称")) { TextField(d.usual.text, text: $name).multilineTextAlignment(.trailing) }
                    FadeLine(inset: 16)
                    Line(T("地址")) { TextField(d.hint.text, text: $base).multilineTextAlignment(.trailing).keyboardType(.URL).autocorrectionDisabled().textInputAutocapitalization(.never).font(.footnote.monospaced()) }
                    FadeLine(inset: 16)
                    Line(T("格式")) {
                        Choice(name: T("格式"), all: d.formats.list.map { ($0.id.text, $0.name.text) }, now: d.format.text) { put($0) }
                        Button(T("识别")) {
                            put()
                            core.act("api.identify")
                        }
                        .font(.footnote.weight(.semibold)).buttonStyle(.plain).padding(.horizontal, 12).frame(height: 34).background(P.raise, in: .capsule).disabled(d.asking.yes)
                    }
                    FadeLine(inset: 16)
                    if d.asking.yes { ProgressView().padding(16) }
                    if d.builtin.exists {
                        HStack {
                            Text(T("「{}」已经内置", d.builtin.name.text)).foregroundStyle(P.sub)
                            Spacer()
                            Button(T("使用内置的")) {
                                let to = d.builtin.id.text
                                dismiss()
                                Shell.shared.provider(to)
                            }
                        }
                        .font(.footnote).padding(16)
                    }
                    if of != nil { Button(T("删除提供商"), systemImage: "trash", role: .destructive) { deleting = true }.font(.footnote.weight(.semibold)).tint(P.red).padding(20) }
                }
            }
            .page().navigationTitle(T(of == nil ? "添加提供商" : "提供商设置")).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button(T("取消")) { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button(T("保存")) {
                        put()
                        let r = core.act("api.save_own")
                        guard let id = r.string else { return }
                        dismiss()
                        if of == nil { Shell.shared.settings.append(SettingsPage.provider(id)) }
                    }
                    .disabled(d.asking.yes)
                }
            }
            .confirmationDialog(T("删除提供商和它的密钥？"), isPresented: $deleting, titleVisibility: .visible) {
                Button(T("删除"), role: .destructive) {
                    core.act("api.remove_own", ["of": of ?? ""])
                    dismiss()
                    gone()
                }
            }
        }
        .notices()
        .onAppear {
            if let of { core.act("api.set_own", ["of": of]) } else { core.act("api.new_own") }
            (name, base) = (core.drafted.name.text, core.drafted.base.text)
        }
        .onDisappear { core.act("api.drop_draft") }
        .onChange(of: d.name.text) { name = d.name.text }
        .onChange(of: d.base.text) { base = d.base.text }
        .onChange(of: d.error.text) { if let e = d.error.string { core.say(e, error: true) } }
    }

    private func put(_ format: String? = nil) { core.act("api.draft", ["name": name, "base": base, "format": format ?? core.drafted.format.text]) }
}
