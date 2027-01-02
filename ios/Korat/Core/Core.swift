import QuartzCore
import SwiftUI
import UIKit

/// The core (Rust, `app/src/phone`) as the interface has it: the pieces of its state, each told anew when it changed, and what it is asked to do.
/// Nothing of the app's state is kept anywhere else on this side.
@Observable
final class Core {
    static let shared = Core()

    private(set) var app = J.none
    private(set) var link = J.none
    private(set) var plugins = J.none
    private(set) var instances = J.none
    private(set) var queue = J.none
    private(set) var tabs = J.none
    private(set) var canvas = J.none
    /// The one thing chosen on the canvas, with all of it.
    private(set) var node = J.none

    /// An instance being made or set; the providers of media models, the one whose page is open, one of the user's own being set. Told while they are.
    private(set) var setup = J.none
    private(set) var providers = J.none
    private(set) var provider = J.none
    private(set) var drafted = J.none

    /// What the core said once: a notice up now, a listing that was asked for.
    var notices: [Notice] = []
    private(set) var folders = J.none
    private(set) var looked: [String: J] = [:]

    /// The interface's texts in its language, by the Chinese ones.
    private(set) var words: [String: String] = [:]
    private(set) var speaks = "zh"

    #if DEBUG
    /// Ticks, and their seconds.
    @ObservationIgnored var ticked = (0, 0.0)
    /// How long the core took to begin.
    @ObservationIgnored var began = 0.0
    #endif
    @ObservationIgnored private var due = false
    @ObservationIgnored private var started = false

    struct Notice: Identifiable, Equatable {
        let id = UUID()
        let text: String
        let error: Bool
    }

    /// Where the app's files are. (In the folder the Files app shows of it are only the outputs: see `Files`.)
    static let folder: URL = {
        var dir = URL.applicationSupportDirectory.appending(path: "Korat", directoryHint: .isDirectory)
        // (a test has a folder of its own, empty at its start: nothing of the user's is touched)
        if let test = test {
            dir = FileManager.default.temporaryDirectory.appending(path: "test-\(test)", directoryHint: .isDirectory)
            if ProcessInfo.processInfo.environment["KORAT_TEST_GOES_ON"] == nil { try? FileManager.default.removeItem(at: dir) }
        }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    static let test = ProcessInfo.processInfo.environment["KORAT_TEST"].map { $0.filter(\.isLetter) }.flatMap { $0.isEmpty ? nil : $0 }

    func start() {
        guard !started else { return }
        started = true
        // (the languages of the system, the first that there is one of)
        setenv("LANGUAGE", Self.test != nil ? "zh" : Locale.preferredLanguages.joined(separator: ":"), 1)
        setenv("KORAT_APP_DIR", Self.folder.path, 1)
        // Application Support is the local home, even when the sandbox moves.
        setenv("KORAT_HOME", Self.folder.path, 1)
        let host = KoratHost(wake: wakeUp, poster: posterOf)
        #if DEBUG
        let at = CACurrentMediaTime()
        defer { began = CACurrentMediaTime() - at }
        #endif
        korat_start(Self.folder.path, host)
        ask("dark", ["on": UITraitCollection.current.userInterfaceStyle != .light])
        readWords()
        tick()
    }

    fileprivate func woken() {
        // (a run tells of itself many times a second: once a frame is as often as anybody sees it)
        guard !due else { return }
        due = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0 / 60) {
            self.due = false
            self.tick()
        }
    }

    // MARK: asking

    @discardableResult
    func ask(_ what: String, _ with: [String: Any] = [:]) -> J {
        guard started else { return .none }
        var body = with
        body["do"] = what
        guard let data = try? JSONSerialization.data(withJSONObject: body) else { return .none }
        var len = 0
        let p = data.withUnsafeBytes { korat_ask($0.bindMemory(to: UInt8.self).baseAddress!, data.count, &len) }
        let answer = J.parse(Data(bytes: p, count: len))
        korat_free(p, len)
        if let wrong = answer.error.string, !wrong.isEmpty { say(wrong, error: true) }
        return answer.ok
    }

    /// Asks, and has what came of it at once.
    @discardableResult
    func act(_ what: String, _ with: [String: Any] = [:]) -> J {
        if ["add", "paste", "drop"].contains(what) { CanvasView.shared.isMet() }
        let r = ask(what, with)
        tick()
        return r
    }

    /// Takes what the core has to say.
    func tick() {
        guard started else { return }
        #if DEBUG
        let began = CACurrentMediaTime()
        defer { ticked = (ticked.0 + 1, ticked.1 + CACurrentMediaTime() - began) }
        #endif
        var len = 0
        let p = korat_tick(&len)
        defer { korat_free(p, len) }
        CanvasView.shared.wake()
        guard len > 2 else { return }
        let all = J.parse(Data(bytesNoCopy: p, count: len, deallocator: .none))
        if all.app.exists {
            let spoke = app.speaks.string
            app = all.app
            if spoke != nil, spoke != app.speaks.string { readWords() }
        }
        if all.link.exists { link = all.link }
        if all.plugins.exists { plugins = all.plugins }
        if all.instances.exists { instances = all.instances }
        if all.queue.exists {
            queue = all.queue
            Work.shared.follow(queue)
        }
        if all.tabs.exists { tabs = all.tabs }
        if all.canvas.exists { canvas = all.canvas }
        if (all.raw as? [String: Any])?["node"] != nil { node = all.node }
        if all.setup.exists { setup = all.setup }
        if all.providers.exists { providers = all.providers }
        if all.provider.exists { provider = all.provider }
        if all.drafted.exists { drafted = all.drafted }
        for s in all.said.list { heard(s) }
    }

    private func heard(_ s: J) {
        if let words = s.notice.string { say(words, error: s.error.yes) }
        if let url = s.open.string.flatMap(URL.init(string:)), ["http", "https"].contains(url.scheme) { UIApplication.shared.open(url) }
        if let text = s.copy.string { UIPasteboard.general.string = text }
        if s.folders.exists { folders = s.folders }
        if let of = s.looked.asked.string { looked[of] = s.looked.file }
    }

    func say(_ words: String, error: Bool = false) {
        // (said again it is the same one, up for as long again)
        notices.removeAll { $0.text == words }
        notices.append(Notice(text: words, error: error))
        if notices.count > 3 { notices.removeFirst(notices.count - 3) }
        if error { Touch.failed() }
        UIAccessibility.post(notification: .announcement, argument: words)
    }

    // MARK: words

    private func readWords() {
        let w = ask("words")
        speaks = w.speaks.text
        words = (w.words.raw as? [String: String]) ?? [:]
    }

    // MARK: shorthands

    var openInstance: J { instances.list.first { $0.open.yes } ?? .none }
    var isOpen: Bool { app.open.exists }
    var runs: Bool { !queue.runs.list.isEmpty }
}

/// The core has something to tell. From any thread, so it is no closure of the main one's.
nonisolated private func wakeUp() { DispatchQueue.main.async { MainActor.assumeIsolated { Core.shared.woken() } } }

/// A text of the interface in its language. `{}` in it is what is given.
func T(_ zh: String, _ with: CustomStringConvertible...) -> String {
    var s = Core.shared.words[zh] ?? zh
    for w in with { if let r = s.range(of: "{}") { s.replaceSubrange(r, with: w.description) } }
    // (`{1|file|files}`: by the first of what is put in, as the core's own texts have it)
    while let r = s.range(of: #"\{\d+\|[^{}|]*\|[^{}|]*\}"#, options: .regularExpression) {
        let parts = s[r].dropFirst().dropLast().split(separator: "|", omittingEmptySubsequences: false)
        let i = (Int(parts[0]) ?? 1) - 1
        s.replaceSubrange(r, with: with.indices.contains(i) && with[i].description == "1" ? parts[1] : parts[2])
    }
    return s
}

enum Keyboard {
    static func away() { UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil) }
}

/// What a finger feels.
enum Touch {
    private static let tap = UIImpactFeedbackGenerator(style: .medium)
    private static let light = UISelectionFeedbackGenerator()
    static func held() { tap.impactOccurred() }
    static func ticked() { light.selectionChanged() }
    static func failed() { UINotificationFeedbackGenerator().notificationOccurred(.error) }
    static func done() { UINotificationFeedbackGenerator().notificationOccurred(.success) }
}
