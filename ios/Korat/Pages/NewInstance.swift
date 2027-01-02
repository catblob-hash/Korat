import SwiftUI

/// An instance made in three steps, or found: the machine, then what is on it already, or a new one.
struct NewInstance: View {
    @State private var core = Core.shared
    @State private var path: [Step] = []
    @Environment(\.dismiss) private var dismiss

    enum Step: Hashable { case machine, fresh, folder(Int) }

    var body: some View {
        NavigationStack(path: $path) {
            WhichMachine(path: $path)
                .navigationDestination(for: Step.self) { s in
                    switch s {
                    case .machine: OnMachine(path: $path, done: joined)
                    case .fresh: Fresh(path: $path)
                    case .folder(let i): Folders(at: i) { path.removeLast() }
                    }
                }
                .toolbar { ToolbarItem(placement: .cancellationAction) { Button(T("取消")) { dismiss() } } }
        }
        .tint(P.text).interactiveDismissDisabled(core.setup.progress.exists).notices()
        .onAppear { core.act("new") }
        .onDisappear { core.act("done_with_it") }
        // (made: it is open already)
        .onChange(of: core.app.open.u64) { if core.app.open.exists { joined(core.app.open.u64) } }
    }

    private func joined(_ id: UInt64) {
        dismiss()
        Shell.shared.enter(id)
    }
}

private struct WhichMachine: View {
    @Binding var path: [NewInstance.Step]
    @State private var core = Core.shared
    @State private var host = ""
    @State private var user = ""
    @State private var port = ""
    @State private var key = ""
    @FocusState private var on: Field?
    enum Field { case host, user, port }

    /// The machines there are instances on: a tap fills one in.
    private var known: [String] {
        var seen = Set<String>()
        return core.instances.list.filter { $0.mode.string == "ssh" }.map(\.host.text).filter { seen.insert($0).inserted }
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 0) {
                GroupName(T("SSH 主机"))
                field("主机", $host, .host, "192.168.1.10").keyboardType(.URL).textContentType(.URL)
                FadeLine(inset: 16)
                field("用户名", $user, .user, "root").textContentType(.username)
                FadeLine(inset: 16)
                field("端口", $port, .port, "22").keyboardType(.numberPad)
                FadeLine(inset: 16)
                KeyChoice(key: $key)
                if !known.isEmpty {
                    GroupName(T("用过的机器")).padding(.top, 8)
                    ForEach(known, id: \.self) { h in
                        Button {
                            let at = h.split(separator: "@", maxSplits: 1).map(String.init)
                            (user, host) = at.count == 2 ? (at[0], at[1]) : ("", h)
                        } label: { Line(h) { Image(systemName: "arrow.up.left").font(.caption).foregroundStyle(P.dim) }.contentShape(.rect) }.buttonStyle(.plain)
                        FadeLine(inset: 16)
                    }
                }
                GroupName(T("无引擎")).padding(.top, 8)
                Button {
                    core.act("machine", ["none": true])
                    path.append(.fresh)
                } label: {
                    Line(T("只用这台手机")) {
                        Text(T("图像处理和 API 节点")).foregroundStyle(P.dim)
                        Image(systemName: "chevron.right").font(.caption2.weight(.semibold)).foregroundStyle(P.dim)
                    }
                    .contentShape(.rect)
                }
                .buttonStyle(.plain).accessibilityIdentifier("no-engine")
            }
            .padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.interactively)
        .page().navigationTitle(T("新建实例")).navigationBarTitleDisplayMode(.inline)
        .safeAreaInset(edge: .bottom) { Button(T("连接"), action: go).buttonStyle(.solidWide).disabled(host.trimmingCharacters(in: .whitespaces).isEmpty).padding(12) }
    }

    private func field(_ name: String, _ to: Binding<String>, _ f: Field, _ hint: String) -> some View {
        Line(T(name)) { TextField(hint, text: to).focused($on, equals: f).multilineTextAlignment(.trailing).autocorrectionDisabled().textInputAutocapitalization(.never).submitLabel(.go).onSubmit(go).accessibilityIdentifier("ssh-\(f)") }
    }

    private func go() {
        // (typed whole into one field: `user@host:port`, or the ssh command)
        var h = host.trimmingCharacters(in: .whitespaces)
        if h.hasPrefix("ssh ") { h = String(h.dropFirst(4)) }
        let words = h.split(separator: " ").map(String.init)
        if let p = words.firstIndex(of: "-p"), words.indices.contains(p + 1) { port = words[p + 1] }
        h = words.last { !$0.hasPrefix("-") && $0 != port } ?? h
        if let at = h.firstIndex(of: "@") { (user, h) = (String(h[..<at]), String(h[h.index(after: at)...])) }
        if let c = h.lastIndex(of: ":"), h.filter({ $0 == ":" }).count == 1, let n = Int(h[h.index(after: c)...]) { (port, h) = (String(n), String(h[..<c])) }
        guard !h.isEmpty else { return }
        host = h
        var with: [String: Any] = ["host": user.isEmpty ? h : "\(user)@\(h)", "key": key]
        if let p = Int(port) { with["port"] = p }
        on = nil
        core.act("machine", with)
        path.append(.machine)
    }
}

/// Which key is used to log in: the app's own, or one brought along.
private struct KeyChoice: View {
    @Binding var key: String
    @State private var names: [String] = []
    var body: some View {
        Group {
            if !names.isEmpty {
                Line(T("密钥")) {
                    Choice(name: T("密钥"), all: [("", T("这台手机的"))] + names.map { ("key:" + $0, $0) }, now: key) { key = $0 }
                }
            }
        }
        .onAppear { names = Core.shared.ask("ssh_keys").own.strings }
    }
}

/// What was found on the machine; what it needs first is done right here.
private struct OnMachine: View {
    @Binding var path: [NewInstance.Step]
    let done: (UInt64) -> Void
    @State private var core = Core.shared
    @State private var password = ""
    /// The public half of the key that was not taken.
    @State private var line = ""
    /// It was tried again: what comes of it is said, the page alone would look as if nothing had happened.
    @State private var again = false

    var body: some View {
        let s = core.setup, p = s.probe
        ScrollView {
            VStack(spacing: 0) {
                switch p.lacks.string {
                case "host_key"?: trust(p)
                case "auth"?: login(p)
                case .some:
                    Nothing(p.words.text)
                    Button(T("重试")) { core.act("look") }.buttonStyle(.solid)
                case nil: if p.exists { found(p) } else { ProgressView().frame(maxWidth: .infinity).padding(48) }
                }
            }
            .padding(.bottom, 24)
        }
        .page().navigationTitle(s.host.text).navigationBarTitleDisplayMode(.inline)
        .onChange(of: p.count.int, initial: true) { if p.count.int > 0 { core.act("there") } }
        .onChange(of: s.error.text) { if let e = s.error.string { core.say(e, error: true) } }
        .onChange(of: s.busy.yes) {
            guard again, !s.busy.yes else { return }
            again = false
            if p.lacks.string == "auth" { core.say(T("{} 还是没接受这把公钥", s.host.text), error: true) }
        }
    }

    private func trust(_ p: J) -> some View {
        VStack(spacing: 14) {
            Image(systemName: "lock.shield").font(.system(size: 34)).foregroundStyle(P.sub)
            Text(T("第一次连接这台机器")).font(.headline)
            if let f = p.fingerprint.string { Text(f).font(.footnote.monospaced()).foregroundStyle(P.sub).textSelection(.enabled).multilineTextAlignment(.center) }
            Button(T("信任并继续")) { core.act("look", ["trust": true]) }.buttonStyle(.solidWide).accessibilityIdentifier("trust")
        }
        .padding(28).frame(maxWidth: .infinity)
    }

    /// Its key was not taken. A password helps only where one is taken at all; the key can always be put there by hand.
    private func login(_ p: J) -> some View {
        VStack(spacing: 14) {
            Text(T("这台手机还不能登录")).font(.headline)
            if p.password.yes {
                SecureField(T("密码"), text: $password).textContentType(.password).submitLabel(.go).onSubmit(letIn).padding(.horizontal, 12).frame(height: 44).well()
                Text(T("只用这一次：登录后把手机的公钥加到那台机器，以后不用密码")).font(.caption).foregroundStyle(P.dim).multilineTextAlignment(.center)
                Button(T("登录"), action: letIn).buttonStyle(.solidWide).disabled(password.isEmpty || core.setup.busy.yes)
            }
            Text(T(p.password.yes ? "或者自己放公钥" : "这台机器不收密码，只认密钥")).font(.subheadline).foregroundStyle(P.sub).padding(.top, p.password.yes ? 18 : 0)
            Button {
                UIPasteboard.general.string = line
                core.say(T("公钥已复制"))
            } label: {
                HStack(alignment: .top, spacing: 10) {
                    Text(line).font(.caption.monospaced()).foregroundStyle(P.sub).multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
                    Image(systemName: "doc.on.doc").font(.footnote).foregroundStyle(P.text)
                }
                .padding(12).well().contentShape(.rect)
            }
            .buttonStyle(.plain).accessibilityLabel(T("复制公钥")).accessibilityIdentifier("public-key")
            Text(T("放到 {} 的 ~/.ssh/authorized_keys 里，单独一行", core.setup.host.text)).font(.caption).foregroundStyle(P.dim).multilineTextAlignment(.center)
            let retry = Button(T("已放好，重试")) {
                again = true
                core.act("look")
            }
            .disabled(core.setup.busy.yes).accessibilityIdentifier("again")
            if p.password.yes { retry.font(.footnote.weight(.medium)).buttonStyle(.plain).foregroundStyle(P.sub).padding(8) } else { retry.buttonStyle(.solidWide) }
        }
        .padding(24)
        .onAppear {
            let key = core.setup.key.text
            line = key.hasPrefix("key:") ? core.ask("ssh_line", ["name": String(key.dropFirst(4))]).text : core.ask("ssh_keys").mine.text
        }
    }

    private func letIn() {
        core.act("let_in", ["password": password])
        password = ""
    }

    @ViewBuilder private func found(_ p: J) -> some View {
        Text(p.summary.text).font(.footnote).foregroundStyle(P.sub).frame(maxWidth: .infinity, alignment: .leading).padding(16)
        ForEach(p.problems.strings, id: \.self) { Why(words: $0) }
        if p.count.int > 0 {
            GroupName(T("已有的实例"))
            if p.there.list.isEmpty { ProgressView().padding(20) }
            ForEach(p.there.list, id: \.name.text) { i in
                Button {
                    if !i.known.yes { done(core.act("join", ["name": i.name.text]).u64) }
                } label: {
                    HStack(spacing: 12) {
                        Circle().fill(i.runs.yes ? P.eye : P.track).frame(width: 9, height: 9)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(i.name.text).font(.body.weight(.medium))
                            Text(i.version.text).font(.caption).foregroundStyle(P.dim)
                        }
                        Spacer()
                        Text(T(i.known.yes ? "已添加" : "添加")).font(.footnote.weight(.semibold)).foregroundStyle(i.known.yes ? P.dim : P.text)
                    }
                    .padding(.horizontal, 16).frame(minHeight: 58).contentShape(.rect)
                }
                .buttonStyle(.plain).disabled(i.known.yes).accessibilityIdentifier("join-\(i.name.text)")
                FadeLine(inset: 16)
            }
        }
        if p.problems.list.isEmpty { Button(T("新建一个")) { path.append(.fresh) }.buttonStyle(.solidWide).padding(24).accessibilityIdentifier("make") }
    }
}

/// The backend a new instance gets, where its models are, its name.
private struct Fresh: View {
    @Binding var path: [NewInstance.Step]
    @State private var core = Core.shared
    @State private var name = ""
    @FocusState private var naming: Bool

    var body: some View {
        let s = core.setup, engine = s.mode.string == "ssh"
        ScrollView {
            VStack(spacing: 0) {
                Line(T("名称")) { TextField(s.name.text, text: $name).focused($naming).multilineTextAlignment(.trailing).submitLabel(.done).accessibilityIdentifier("name") }
                FadeLine(inset: 16)
                if engine {
                    BackendRows(s: s)
                    DirRows(s: s) { path.append(.folder($0)) }
                }
            }
            .padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.interactively)
        .page().navigationTitle(T("新建实例")).navigationBarTitleDisplayMode(.inline)
        .safeAreaInset(edge: .bottom) {
            VStack(spacing: 10) {
                Working(s: s)
                Button(T("创建")) {
                    naming = false
                    core.act("create")
                }
                .buttonStyle(.solidWide).disabled(s.busy.yes || engine && !s.version.exists).accessibilityIdentifier("create")
            }
            .padding(12)
        }
        .onChange(of: name) { core.act("draft", ["name": name]) }
        .onChange(of: s.error.text) { if let e = s.error.string { core.say(e, error: true) } }
    }
}

/// The version of a backend, and the module for the machine's device.
struct BackendRows: View {
    let s: J
    /// The version there is, among those on offer or not.
    private var unlisted: String? {
        let now = s.version.text
        return s.offers.list.contains { $0.version.text == now } ? nil : now
    }
    private var module: String { s.modules.list.first { $0.on.yes }?.id.text ?? "" }

    var body: some View {
        Line(T("服务端版本")) {
            if s.offers.list.isEmpty { Text(s.no_releases.string ?? (s.reading.yes ? "" : T("没有适合这台机器的版本"))).foregroundStyle(P.dim) } else {
                Choice(name: T("服务端版本"), all: s.offers.list.map { ($0.version.text, $0.label.text) } + (unlisted.map { [($0, $0)] } ?? []), now: s.version.text) { Core.shared.act("pick", ["version": $0]) }
            }
        }
        FadeLine(inset: 16)
        if s.modules.list.count > 1 {
            Line(T("Kernel 库")) {
                Choice(name: T("Kernel 库"), all: s.modules.list.map { ($0.id.text, $0.name.text) }, now: module) { Core.shared.act("pick", ["version": s.version.text, "module": $0]) }
            }
            FadeLine(inset: 16)
        }
    }
}

/// The folders on the machine its models are in.
struct DirRows: View {
    let s: J
    let pick: (Int) -> Void
    var body: some View {
        GroupName(T("模型目录")) { Button(T("添加"), systemImage: "plus") { pick(s.dirs.strings.count) }.labelStyle(.iconOnly).buttonStyle(.plain).frame(width: 40, height: 36) }.padding(.top, 8)
        ForEach(Array(s.dirs.strings.enumerated()), id: \.offset) { i, d in
            HStack(spacing: 4) {
                Button { pick(i) } label: { Text(d).font(.subheadline.monospaced()).lineLimit(1).truncationMode(.head).frame(maxWidth: .infinity, minHeight: 46, alignment: .leading).contentShape(.rect) }.buttonStyle(.plain)
                Round(icon: "xmark", name: "移除") {
                    var all = s.dirs.strings
                    all.remove(at: i)
                    Core.shared.act("draft", ["dirs": all])
                }
            }
            .padding(.leading, 16).padding(.trailing, 6)
            FadeLine(inset: 16)
        }
        if s.dirs.strings.isEmpty { Text(T("默认：安装位置下的 models")).font(.footnote).foregroundStyle(P.dim).frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 16).padding(.vertical, 8) }
    }
}

/// How far the work on the machine is.
struct Working: View {
    let s: J
    var body: some View {
        if s.progress.exists {
            let (done, all) = (s.progress[0].number ?? 0, max(s.progress[1].number ?? 1, 1))
            VStack(spacing: 6) {
                ProgressView(value: min(done / all, 1)).tint(P.eye)
                Text("\(s.moving.text) \(Int64(done).formatted(.byteCount(style: .file))) / \(Int64(all).formatted(.byteCount(style: .file)))").font(.caption.monospacedDigit()).foregroundStyle(P.sub)
            }
            .padding(.horizontal, 16)
        } else if s.busy.yes { ProgressView() }
    }
}

/// The folders of the machine, to pick one.
struct Folders: View {
    let at: Int
    let done: () -> Void
    @State private var core = Core.shared
    @State private var here = J.none
    @State private var asked = 0

    var body: some View {
        List {
            if let up = here.up.string { row("..", up, "arrow.up") }
            ForEach(here.dirs.list, id: \.path.text) { d in row(d.name.text, d.path.text, "folder") }
            ForEach(here.files.list, id: \.name.text) { f in
                HStack {
                    Label(f.name.text, systemImage: "doc").lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Text(Int64(f.bytes.number ?? 0).formatted(.byteCount(style: .file)))
                }
                .font(.footnote).foregroundStyle(P.dim).listRowBackground(P.ground).listRowSeparatorTint(P.divider)
            }
        }
        .listStyle(.plain).page().overlay { if here.denied.yes { Nothing(T("无法读取这个文件夹")) } }
        .navigationTitle(here.path.string ?? "").navigationBarTitleDisplayMode(.inline)
        .safeAreaInset(edge: .bottom) {
            Button(T("用这个文件夹")) {
                var all = core.setup.dirs.strings
                if all.indices.contains(at) { all[at] = here.path.text } else { all.append(here.path.text) }
                core.act("draft", ["dirs": all])
                done()
            }
            .buttonStyle(.solidWide).disabled(!here.exists).padding(12)
        }
        .onAppear { go(core.setup.dirs.strings.indices.contains(at) ? core.setup.dirs.strings[at] : "") }
        .onChange(of: core.folders) {
            guard core.folders.asked.int == asked else { return }
            if let e = core.folders.error.string { core.say(e, error: true) } else { here = core.folders }
        }
    }

    private func go(_ path: String) {
        asked += 1
        core.ask("folders", ["path": path, "asked": asked])
    }

    private func row(_ name: String, _ path: String, _ icon: String) -> some View {
        Button { go(path) } label: { Label(name, systemImage: icon).font(.subheadline).foregroundStyle(name.hasPrefix(".") && name != ".." ? P.dim : P.text) }.listRowBackground(P.ground).listRowSeparatorTint(P.divider)
    }
}

/// An instance's details, kept together: its name, its backend, its folders, what it is started with.
struct DetailsSheet: View {
    let id: UInt64
    @State private var core = Core.shared
    @State private var path: [NewInstance.Step] = []
    @State private var name = ""
    @State private var args = ""
    @FocusState private var typing: Bool
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let s = core.setup, engine = s.mode.string == "ssh"
        NavigationStack(path: $path) {
            ScrollView {
                VStack(spacing: 0) {
                    Line(T("名称")) { TextField("", text: $name).multilineTextAlignment(.trailing).focused($typing) }
                    FadeLine(inset: 16)
                    if engine, let w = s.probe.words.string { Why(words: w) }
                    if engine, s.probe.summary.exists {
                        BackendRows(s: s)
                        DirRows(s: s) { path.append(.folder($0)) }
                    }
                    GroupName(T("启动参数")).padding(.top, 8)
                    TextField("--…", text: $args, axis: .vertical).focused($typing).font(.footnote.monospaced()).autocorrectionDisabled().textInputAutocapitalization(.never).lineLimit(2...6).padding(12).well().padding(.horizontal, 16).padding(.bottom, 8)
                    ForEach(s.options.list.filter { !$0.all.list.isEmpty }, id: \.name.text) { g in
                        GroupName(g.name.text)
                        ForEach(g.all.list, id: \.flag.text) { o in
                            StartOption(o: o)
                            FadeLine(inset: 16)
                        }
                    }
                }
                .padding(.bottom, 24)
            }
            .scrollDismissesKeyboard(.interactively).page().navigationTitle(T("详情")).navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: NewInstance.Step.self) { if case .folder(let i) = $0 { Folders(at: i) { path.removeLast() } } }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button(T("取消")) { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button(T("保存")) { save() }.disabled(!s.unsaved.yes || s.busy.yes) }
            }
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 6) {
                    Working(s: s)
                    if s.restarts.yes, !s.busy.yes { Label(T("保存后会重启"), systemImage: "arrow.clockwise").font(.caption).foregroundStyle(P.amber) }
                }
                .padding(.bottom, 8)
            }
        }
        .tint(P.text).notices()
        .onAppear {
            core.act("details", ["id": id])
            (name, args) = (core.setup.name.text, core.setup.args.text)
        }
        .onDisappear { core.act("done_with_it") }
        .onChange(of: name) { if name != core.setup.name.text { core.act("draft", ["name": name]) } }
        .onChange(of: args) { if args != core.setup.args.text { core.act("draft", ["args": args]) } }
        .onChange(of: core.setup.args.text) { if !typing { args = core.setup.args.text } }
        .onChange(of: core.setup.error.text) { if let e = core.setup.error.string { core.say(e, error: true) } }
    }

    private func save() {
        typing = false
        core.act("keep")
        // (what is only this app's is kept at once; what is done on the machine shows how far it is)
        if !core.setup.busy.yes { dismiss() }
    }
}

private struct StartOption: View {
    let o: J
    @State private var typed = ""
    @FocusState private var on: Bool

    private func set(_ v: String?) { Core.shared.act("option", ["flag": o.flag.text, "value": v ?? NSNull()]) }

    var body: some View {
        switch o.kind.string {
        case "switch": Toggle(isOn: .init(get: { o.value.exists }, set: { set($0 ? "" : nil) })) { Text(o.name.text).foregroundStyle(P.sub) }.font(.subheadline).tint(P.dim).padding(.horizontal, 16).frame(minHeight: 46)
        case "one":
            Line(o.name.text) {
                Choice(name: o.name.text, all: o.of.list.map { ($0.value.text, $0.label.text) }, now: o.value.string ?? o.of[0].value.text) { set($0 == o.of[0].value.text ? nil : $0) }
            }
        default:
            Line(o.name.text) {
                TextField(o.hint.text, text: $typed).focused($on).multilineTextAlignment(.trailing).autocorrectionDisabled().textInputAutocapitalization(.never).keyboardType(.numbersAndPunctuation).submitLabel(.done)
                if o.kind.string == "maybe" { Toggle("", isOn: .init(get: { o.value.exists }, set: { set($0 ? typed : nil) })).labelsHidden().tint(P.dim) }
            }
            .onChange(of: o.value.text, initial: true) { if !on { typed = o.value.text } }
            .onChange(of: on) { if !on, typed != o.value.text { set(typed.isEmpty && o.kind.string == "value" ? nil : typed) } }
        }
    }
}
