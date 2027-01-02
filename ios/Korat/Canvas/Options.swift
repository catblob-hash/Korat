import SwiftUI

/// An option of a node: its name, and what sets it.
struct OptionRow: View {
    let id: UInt64
    let o: J
    @State private var editing = false

    var body: some View {
        if o.wired.exists {
            NavigationLink { Partners(id: id, k: o.wired.port.int, out: false, name: o.name.text) } label: {
                HStack(spacing: 10) {
                    Dot(color: o.wired.color.text)
                    Text(o.name.text).foregroundStyle(P.sub)
                    Spacer(minLength: 8)
                    Text(o.wired.words.string ?? o.wired.title.text).lineLimit(1)
                    Image(systemName: "chevron.right").font(.caption2.weight(.semibold)).foregroundStyle(P.dim)
                }
                .font(.subheadline).padding(.horizontal, 16).frame(minHeight: 48).contentShape(.rect)
            }
            .buttonStyle(.plain)
        } else {
            kind.contextMenu { if o.port.exists { Button(T("接一根线…"), systemImage: "point.topleft.down.to.point.bottomright.curvepath") { wire() } } }
        }
    }

    private func wire() {
        Core.shared.act("wait", ["id": id, "k": o.port.int, "out": false])
        Desk.shared.panel = nil
    }

    @ViewBuilder private var kind: some View {
        switch o.kind.string {
        case "text": if o.lines.yes { WordsRow(id: id, o: o) } else { LineRow(id: id, o: o) }
        case "number": NumberRow(id: id, o: o)
        case "choice": ChoiceRow(id: id, o: o)
        case "toggle":
            Toggle(isOn: .init(get: { o.value.yes }, set: {
                Core.shared.act("set", ["id": id, "key": o.key.text, "value": $0])
                Core.shared.act("saved")
            })) { Text(o.name.text).foregroundStyle(P.sub) }
                .font(.subheadline).tint(P.dim).padding(.horizontal, 16).frame(minHeight: 48).accessibilityIdentifier(o.key.text)
        case "color": ColorRow(id: id, o: o)
        case "loras": LorasRow(id: id, o: o)
        case "button": button
        default: EmptyView()
        }
    }

    @ViewBuilder private var button: some View {
        switch o.opens.string {
        case "rest":
            Button { Core.shared.act("press", ["id": id, "key": o.key.text]) } label: {
                HStack {
                    Text(o.name.text).foregroundStyle(P.sub)
                    Spacer()
                    Image(systemName: o.value.yes ? "chevron.up" : "chevron.down").font(.caption.weight(.semibold)).foregroundStyle(P.dim)
                }
                .font(.subheadline).padding(.horizontal, 16).frame(minHeight: 48).contentShape(.rect)
            }
            .buttonStyle(.plain)
        case "address":
            Button { Core.shared.act("press", ["id": id, "key": o.key.text]) } label: {
                Label(o.name.text, systemImage: "doc.on.doc")
                    .frame(maxWidth: .infinity, minHeight: 46, alignment: .leading)
            }
            .buttonStyle(.plain).font(.subheadline).padding(.horizontal, 16)
        case "link":
            if !o.name.text.isEmpty {
                Button { Core.shared.act("press", ["id": id, "key": o.key.text]) } label: { Label(o.name.text, systemImage: "arrow.up.right.square").underline().frame(maxWidth: .infinity, minHeight: 46, alignment: .leading) }.buttonStyle(.plain).font(.footnote).foregroundStyle(P.sub).padding(.horizontal, 16)
            }
        case "site": Label(o.name.text, systemImage: "globe").font(.footnote).foregroundStyle(P.sub).frame(maxWidth: .infinity, minHeight: 40, alignment: .leading).padding(.horizontal, 16)
        case "layout", "regions", "marks", "loras":
            Button { editing = true } label: { Text(o.name.text).font(.subheadline.weight(.medium)).frame(maxWidth: .infinity).frame(height: 42).background(P.raise, in: .rect(cornerRadius: P.corner)) }
                .buttonStyle(.plain).padding(.horizontal, 16).padding(.vertical, 8)
                .fullScreenCover(isPresented: $editing) {
                    switch o.opens.string {
                    case "marks": MarkEditor(id: id, key: o.key.text)
                    case "loras": LoraOptions(id: id)
                    default: BoxEditor(id: id)
                    }
                }
        // (what is opened on another computer: a request is written with a keyboard, a plugin's file lies there)
        case "request", "precision", "path", "pick": Text(T("{}：在电脑上设", o.name.text)).font(.footnote).foregroundStyle(P.dim).frame(maxWidth: .infinity, minHeight: 40, alignment: .leading).padding(.horizontal, 16)
        default: EmptyView()
        }
    }
}

/// Words over several lines: as high as they are, up to a point, with a page of their own behind a button.
private struct WordsRow: View {
    let id: UInt64
    let o: J
    @State private var typed = ""
    @State private var large = false
    @FocusState private var on: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(o.name.text).font(.subheadline).foregroundStyle(P.sub)
                Spacer()
                if on { Button(T("完成")) { on = false }.font(.footnote.weight(.semibold)).buttonStyle(.plain) }
                Button { large = true } label: { Image(systemName: "arrow.up.left.and.arrow.down.right").font(.footnote).foregroundStyle(P.dim).frame(width: 36, height: 30) }.buttonStyle(.plain).accessibilityLabel(T("放大"))
            }
            TextField(o.hint.text, text: $typed, axis: .vertical).lineLimit(3...10).focused($on).font(.body).padding(12).well().accessibilityIdentifier(o.key.text)
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
        .onChange(of: o.value.text, initial: true) { if !on { typed = o.value.text } }
        .onChange(of: typed) { if typed != o.value.text { Core.shared.act("set", ["id": id, "key": o.key.text, "value": typed]) } }
        .onChange(of: on) { if !on { Core.shared.act("saved") } }
        .fullScreenCover(isPresented: $large) { Page(name: o.name.text, typed: $typed) }
    }

    private struct Page: View {
        let name: String
        @Binding var typed: String
        @Environment(\.dismiss) private var dismiss
        @FocusState private var on: Bool
        var body: some View {
            NavigationStack {
                TextEditor(text: $typed).focused($on).font(.body).scrollContentBackground(.hidden).padding(.horizontal, 12).background(P.ground).foregroundStyle(P.text)
                    .navigationTitle(name).navigationBarTitleDisplayMode(.inline)
                    .toolbar { ToolbarItem(placement: .confirmationAction) { Button(T("完成")) { dismiss() } } }
            }
            .onAppear { on = true }
            .onDisappear { Core.shared.act("saved") }
        }
    }
}

private struct LineRow: View {
    let id: UInt64
    let o: J
    @State private var typed = ""
    @FocusState private var on: Bool
    var body: some View {
        Line(o.name.text) {
            TextField(o.hint.text, text: $typed).focused($on).multilineTextAlignment(.trailing).submitLabel(.done).autocorrectionDisabled().textInputAutocapitalization(.never)
                .padding(.horizontal, 10).frame(height: 36).frame(maxWidth: 210).well().accessibilityIdentifier(o.key.text)
        }
        .onChange(of: o.value.text, initial: true) { if !on { typed = o.value.text } }
        .onChange(of: typed) { if typed != o.value.text { Core.shared.act("set", ["id": id, "key": o.key.text, "value": typed]) } }
        .onChange(of: on) { if !on { Core.shared.act("saved") } }
    }
}

/// A number: typed, a step at a time (held: many), or slid where its range is one to slide over.
private struct NumberRow: View {
    let id: UInt64
    let o: J

    var body: some View {
        VStack(spacing: 2) {
            Line(o.name.text) {
                HStack(spacing: 0) {
                    if o.dice.exists {
                        Button { Core.shared.act("dice", ["id": id, "on": !o.dice.yes]) } label: { Image(systemName: o.dice.yes ? "dice.fill" : "dice").foregroundStyle(o.dice.yes ? P.text : P.dim).frame(width: 42, height: 40) }
                            .buttonStyle(.plain).accessibilityLabel(T("每次随机")).accessibilityAddTraits(o.dice.yes ? .isSelected : [])
                    } else {
                        Steps(icon: "minus") { step(-1) }
                    }
                    NumberField(value: o.value.number, shown: o.shown.text, hint: o.value.number == 0 ? o.hint.string : nil, whole: o.whole.yes, below: (o.min.number ?? 0) < 0) { Core.shared.act("set", ["id": id, "key": o.key.text, "value": $0]) } done: { Core.shared.act("saved") }
                        .frame(minWidth: 64, maxWidth: o.dice.exists ? 170 : 96).accessibilityIdentifier(o.key.text)
                    if o.dice.exists {
                        Button {
                            Core.shared.act("roll", ["id": id])
                            Touch.ticked()
                        } label: { Image(systemName: "arrow.triangle.2.circlepath").foregroundStyle(P.sub).frame(width: 42, height: 40) }.buttonStyle(.plain).accessibilityLabel(T("换一个"))
                    } else {
                        Steps(icon: "plus") { step(1) }
                    }
                }
                .well()
            }
            if let (low, high, by) = slides {
                Slider(value: .init(get: { min(max(o.value.number ?? low, low), high) }, set: { v in
                    if v != o.value.number { Core.shared.act("set", ["id": id, "key": o.key.text, "value": (v * 1000).rounded() / 1000]) }
                }), in: low...high, step: by) { if !$0 { Core.shared.act("saved") } }
                    .tint(P.dim).padding(.horizontal, 16).padding(.bottom, 8)
            }
        }
    }

    private func step(_ by: Double) { Core.shared.act("step", ["id": id, "key": o.key.text, "by": by]) }

    private var slides: (Double, Double, Double)? {
        guard !o.dice.exists, let low = o.min.number, let high = o.max.number, let by = o.step.number, by > 0, high > low else { return nil }
        let n = (high - low) / by
        return n >= 4 && n <= 200 ? (low, high, by) : nil
    }
}

/// A step, and many while it is held.
struct Steps: View {
    let icon: String
    let act: () -> Void
    @State private var held: Task<Void, Never>?
    var body: some View {
        Image(systemName: icon).font(.footnote.weight(.semibold)).foregroundStyle(P.sub).frame(width: 42, height: 40).contentShape(.rect)
            .onLongPressGesture(minimumDuration: .infinity, maximumDistance: 40) {} onPressingChanged: { down in
                held?.cancel()
                guard down else { return }
                act()
                Touch.ticked()
                held = Task {
                    try? await Task.sleep(for: .milliseconds(420))
                    while !Task.isCancelled {
                        act()
                        try? await Task.sleep(for: .milliseconds(70))
                    }
                }
            }
            .accessibilityAddTraits(.isButton).accessibilityLabel(T(icon == "plus" ? "加" : "减")).accessibilityAction { act() }
    }
}

/// A field for a number, which keeps what is typed until it is one.
struct NumberField: View {
    let value: Double?
    let shown: String
    var hint: String?
    let whole: Bool
    let below: Bool
    let set: (String) -> Void
    let done: () -> Void
    @State private var typed = ""
    @FocusState private var on: Bool

    var body: some View {
        TextField(shown, text: $typed).focused($on).multilineTextAlignment(.center).font(.subheadline.monospacedDigit()).keyboardType(below ? .numbersAndPunctuation : whole ? .numberPad : .decimalPad).submitLabel(.done).frame(height: 40)
            .foregroundStyle(hint != nil && !on ? P.dim : P.text)
            .onChange(of: "\(shown)\(hint ?? "")", initial: true) { if !on { typed = hint ?? shown } }
            .onChange(of: on) {
                if on {
                    typed = shown
                    DispatchQueue.main.async { UIApplication.shared.sendAction(#selector(UIResponder.selectAll(_:)), to: nil, from: nil, for: nil) }
                } else {
                    let t = typed.replacingOccurrences(of: ",", with: ".")
                    if t != shown, !t.isEmpty { set(t) }
                    typed = hint ?? shown
                    done()
                }
            }
            .toolbar { if on { ToolbarItemGroup(placement: .keyboard) { Spacer(); Button(T("完成")) { on = false } } } }
    }
}

private struct ColorRow: View {
    let id: UInt64
    let o: J
    var body: some View {
        Line(o.name.text) {
            if o.value.text.isEmpty, let h = o.hint.string { Text(h).foregroundStyle(P.dim) }
            ColorPicker("", selection: .init(get: { Color(hex: o.value.text) ?? .black }, set: { Core.shared.act("set", ["id": id, "key": o.key.text, "value": $0.hex]) }), supportsOpacity: false).labelsHidden().onDisappear { Core.shared.act("saved") }
        }
    }
}

/// A choice: a menu where they are few and plain, a page to search where they are files, models or keys.
private struct ChoiceRow: View {
    let id: UInt64
    let o: J

    var body: some View {
        if o.from.text.isEmpty {
            HStack(spacing: 0) {
                Text(o.name.text).foregroundStyle(P.sub).padding(.leading, 16)
                Spacer(minLength: 0)
                // (over a part of the row: from one as wide as the panel the system unfolds the menu out of the panel, which is gone as long)
                Menu {
                    let all = Core.shared.ask("choices", ["id": id, "key": o.key.text]).all.list
                    Picker(o.name.text, selection: .init(get: { o.value.text }, set: { Core.shared.act("choose", ["id": id, "key": o.key.text, "value": $0]) })) {
                        ForEach(all, id: \.value.text) { c in
                            VStack {
                                Text(c.label.text)
                                if let h = c.hint.string { Text(h) }
                            }
                            .tag(c.value.text)
                        }
                    }
                    .pickerStyle(.inline).labelsHidden()
                } label: { shown(chevron: "chevron.up.chevron.down").padding(.trailing, 16).frame(minWidth: 210, minHeight: 48, alignment: .trailing).contentShape(.rect) }
                    .menuOrder(.fixed).buttonStyle(.plain).accessibilityLabel(o.name.text).accessibilityValue(o.shown.text).accessibilityIdentifier(o.key.text)
            }
            .font(.subheadline)
        } else {
            NavigationLink { if o.from.string == "keys" { KeyPick(id: id, key: o.key.text) } else { ChoicePick(id: id, key: o.key.text, name: o.name.text) } } label: { row(chevron: "chevron.right") }.buttonStyle(.plain).accessibilityIdentifier(o.key.text)
        }
        if let t = o.trouble.string { Text(t).font(.caption).foregroundStyle(P.red).frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 16).padding(.bottom, 8) }
    }

    private func row(chevron: String) -> some View {
        HStack(spacing: 8) {
            Text(o.name.text).foregroundStyle(P.sub)
            Spacer(minLength: 12)
            shown(chevron: chevron)
        }
        .font(.subheadline).padding(.horizontal, 16).frame(minHeight: 48).contentShape(.rect)
    }

    private func shown(chevron: String) -> some View {
        HStack(spacing: 8) {
            Text(o.shown.text).lineLimit(1).truncationMode(.middle).foregroundStyle(o.trouble.exists ? P.red : o.unset.yes ? P.dim : P.text)
            Image(systemName: chevron).font(.caption2.weight(.semibold)).foregroundStyle(P.dim)
        }
    }
}

/// Files to choose from, with a search over them.
struct ChoicePick: View {
    let id: UInt64
    let key: String
    let name: String
    var row: Int?
    @State private var all = J.none
    @State private var q = ""
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let list = all.all.list.filter { q.isEmpty || $0.label.text.localizedCaseInsensitiveContains(q) || $0.hint.text.localizedCaseInsensitiveContains(q) }
        ScrollView {
            LazyVStack(spacing: 0) {
                if let none = all.none.string { if !all.busy.yes { Nothing(none) } }
                ForEach(list, id: \.value.text) { c in
                    Button {
                        var with: [String: Any] = ["id": id, "key": key, "value": c.value.text]
                        if let row { with["row"] = row }
                        Core.shared.act("choose", with)
                        dismiss()
                    } label: {
                        HStack(spacing: 10) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(c.label.text).multilineTextAlignment(.leading)
                                if let h = c.hint.string, !h.isEmpty { Text(h).font(.caption).foregroundStyle(P.dim) }
                            }
                            Spacer(minLength: 8)
                            if c.on.yes { Image(systemName: "checkmark").font(.footnote.weight(.bold)) }
                        }
                        .font(.subheadline).padding(.horizontal, 16).padding(.vertical, 10).frame(minHeight: 48).contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    FadeLine(inset: 16)
                }
            }
            .padding(.bottom, 24)
        }
        .foregroundStyle(P.text).navigationTitle(name).navigationBarTitleDisplayMode(.inline).inPanel()
        .searchable(text: $q, placement: .navigationBarDrawer(displayMode: all.all.list.count > 8 ? .always : .automatic), prompt: T("搜索"))
        .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(T("刷新"), systemImage: "arrow.clockwise") { Core.shared.act("read_models") } } }
        .onChange(of: Core.shared.link.models.int, initial: true) { read() }
        .onChange(of: Core.shared.link.reading.yes) { read() }
    }

    private func read() {
        var with: [String: Any] = ["id": id, "key": key]
        if let row { with["row"] = row }
        all = Core.shared.ask("choices", with)
    }
}

/// The keys an API node can be asked with, by whose they are.
private struct KeyPick: View {
    let id: UInt64
    let key: String
    @State private var all = J.none
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        ScrollView {
            LazyVStack(spacing: 0) {
                ForEach(Array(all.groups.list.enumerated()), id: \.offset) { _, g in
                    if !g.name.text.isEmpty { GroupName(g.name.text) }
                    ForEach(g.keys.list, id: \.value.text) { k in
                        Button {
                            Core.shared.act("choose", ["id": id, "key": key, "value": k.value.text])
                            dismiss()
                        } label: { Line(k.label.text) { if k.on.yes { Image(systemName: "checkmark").font(.footnote.weight(.bold)) } }.contentShape(.rect) }.buttonStyle(.plain)
                        FadeLine(inset: 16)
                    }
                }
                Button { Shell.shared.provider(all.provider.text) } label: { Label(T("密钥设置…"), systemImage: "key").font(.subheadline).frame(maxWidth: .infinity, minHeight: 48, alignment: .leading).padding(.horizontal, 16) }.buttonStyle(.plain)
            }
        }
        .foregroundStyle(P.text).navigationTitle(T("密钥")).navigationBarTitleDisplayMode(.inline).inPanel()
        .onAppear { all = Core.shared.ask("choices", ["id": id, "key": key]) }
    }
}

/// The LoRAs of a loader: each with its file and how strong it is.
private struct LorasRow: View {
    let id: UInt64
    let o: J
    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(o.rows.list.enumerated()), id: \.offset) { i, r in
                VStack(spacing: 4) {
                    HStack(spacing: 4) {
                        NavigationLink { ChoicePick(id: id, key: o.key.text, name: "LoRA", row: i) } label: { Text(r.name.text).lineLimit(1).truncationMode(.middle).frame(maxWidth: .infinity, minHeight: 44, alignment: .leading).contentShape(.rect) }.buttonStyle(.plain)
                        Text(String(format: "%.2f", r.strength.number ?? 1)).font(.subheadline.monospacedDigit()).foregroundStyle(P.sub)
                        Round(icon: "xmark", name: "移除") { Core.shared.act("drop_lora", ["id": id, "row": i]) }
                    }
                    let s = r.strength.number ?? 1
                    Slider(value: .init(get: { s }, set: { v in if v != s { Core.shared.act("strength", ["id": id, "row": i, "value": (v * 100).rounded() / 100]) } }), in: min(s, 0)...max(s, 2), step: 0.05) { if !$0 { Core.shared.act("saved") } }.tint(P.dim)
                }
                .padding(.leading, 16).padding(.trailing, 6).padding(.bottom, 8)
                FadeLine(inset: 16)
            }
            NavigationLink { ChoicePick(id: id, key: o.key.text, name: "LoRA") } label: { Label("LoRA", systemImage: "plus").font(.subheadline.weight(.medium)).frame(maxWidth: .infinity).frame(height: 42).background(P.raise, in: .rect(cornerRadius: P.corner)) }
                .buttonStyle(.plain).padding(.horizontal, 16).padding(.vertical, 8)
        }
        .font(.subheadline)
    }
}
