#if DEBUG
import UIKit

/// A script the app runs by itself, for looking at it without a hand on it: `KORAT_SCRIPT` has its steps, one a line, `;` as well. A step is what the core is asked
/// (`add {"key": "resize"}`), or one of the interface's (`tap 0.5 0.3`, `panel node`, `wait 0.5`, `canvas`, `tab assets`, `whole`).
enum Script {
    static func run() {
        guard let text = ProcessInfo.processInfo.environment["KORAT_SCRIPT"] else { return }
        Task {
            try? await Task.sleep(for: .milliseconds(700))
            for step in text.split(whereSeparator: { $0 == "\n" || $0 == ";" }) { await one(step.trimmingCharacters(in: .whitespaces)) }
            print("SCRIPT done")
        }
    }

    /// Where the slots of the nodes are on the screen, for a test's finger: `x y` of each.
    @Observable final class Told {
        static let shared = Told()
        var slots = ""
    }

    private static func one(_ s: String) async {
        let w = s.split(separator: " ", maxSplits: 1).map(String.init)
        guard let what = w.first else { return }
        let rest = w.count > 1 ? w[1] : ""
        let n = rest.split(separator: " ").compactMap { Double($0) }
        let core = Core.shared, desk = Desk.shared, view = CanvasView.shared
        let at = { (i: Int) in CGPoint(x: n[i] * view.bounds.width, y: n[i + 1] * view.bounds.height) }
        switch what {
        case "wait": try? await Task.sleep(for: .seconds(n.first ?? 0.5))
        case "canvas": if let i = core.instances.list.first { Shell.shared.enter(i.id.u64) }
        case "leave": Shell.shared.leaveCanvas()
        case "tab": Shell.shared.tab = rest == "assets" ? .assets : rest == "settings" ? .settings : .instances
        case "go": Shell.shared.settings.append(rest == "keys" ? SettingsPage.keys : rest == "providers" ? .providers : rest == "about" ? .about : .provider(rest))
        case "instance": if let i = core.instances.list.first { Shell.shared.instances.append(i.id.u64) }
        case "see": desk.viewing = Viewing(files: (core.queue.over[0].made.list + core.node.shown.list).compactMap { f in f.file.string.map { Shown(path: $0, kind: f.kind.text) } })
        case "whole":
            view.showAll()
            print("SCRIPT whole -> \(core.ask("whole").raw.map { "\($0)" } ?? "-") from \(view.place)")
        case "tell":
            let of = ["setup": core.setup, "link": core.link, "queue": core.queue, "instances": core.instances, "canvas": core.canvas, "node": core.node][rest] ?? .none
            let text = (try? JSONSerialization.data(withJSONObject: of.raw ?? NSNull(), options: [.fragmentsAllowed, .withoutEscapingSlashes, .sortedKeys])).map { String(decoding: $0, as: UTF8.self) } ?? "-"
            print("SCRIPT \(rest) \(text.prefix(9000))")
        case "place": print("SCRIPT place \(view.place)")
        case "panel": desk.panel = rest == "node" ? .node : rest == "queue" ? .queue : rest == "add" ? .add(at: nil, wire: false) : rest == "wire" ? .add(at: nil, wire: true) : nil
        case "many": desk.many = rest == "on"
        case "tapped": view.told(.tapped(core.act("tap", ["x": at(0).x, "y": at(0).y])))
        case "select": core.act("select", ["ids": rest.split(separator: " ").compactMap { UInt64($0) }])
        case "view": view.go(.init(x: n[0], y: n[1], zoom: n[2]), over: 0.01)
        case "bench": await bench(rest)
        case "turn":
            view.window?.windowScene?.requestGeometryUpdate(.iOS(interfaceOrientations: rest == "side" ? .landscapeRight : .portrait)) { print("SCRIPT turn \($0.localizedDescription)") }
            try? await Task.sleep(for: .seconds(1.2))
            print("SCRIPT turned \(view.bounds.size)")
        case "say": core.say(rest, error: true)
        case "slots": Told.shared.slots = core.ask("slots").list.filter { $0[0].number != nil }.map { "\($0[0].number ?? 0) \($0[1].number ?? 0)" }.joined(separator: " ")
        default:
            let with = (rest.data(using: .utf8).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]) ?? [:]
            let r = core.act(what, with)
            print("SCRIPT \(what) -> \(r.raw.map { "\($0)".replacingOccurrences(of: "\n", with: " ").prefix(600) } ?? "-")")
        }
        try? await Task.sleep(for: .milliseconds(120))
    }

    /// Frames while the view is moved for some seconds: how many, and what each cost this thread.
    private static func bench(_ how: String) async {
        let view = CanvasView.shared
        view.showAll()
        try? await Task.sleep(for: .seconds(1))
        if how == "rest" {
            view.counted = (0, 0, 0)
            let ticks = Core.shared.ticked.0
            try? await Task.sleep(for: .seconds(3))
            print("SCRIPT bench rest: \(view.counted.0) refreshes, \(Core.shared.ticked.0 - ticks) ticks in 3 s; the core began in \(String(format: "%.0f", Core.shared.began * 1000)) ms")
            return
        }
        let from = view.place
        view.counted = (0, 0, 0)
        CanvasView.seen.withLock { $0.removeAll() }
        let began = CACurrentMediaTime()
        while CACurrentMediaTime() - began < 4 {
            let t = CACurrentMediaTime() - began
            if how.contains("zoom") {
                let z = from.zoom * exp(0.5 + 0.7 * sin(t * 2.2)), k = z / from.zoom, mid = CGPoint(x: view.bounds.midX, y: view.bounds.midY)
                korat_look(Float(mid.x - (mid.x - from.x) * k), Float(mid.y - (mid.y - from.y) * k), Float(z))
            } else { korat_look(Float(from.x + 90 * sin(t * 3)), Float(from.y + 60 * cos(t * 2.3)), Float(from.zoom)) }
            view.wake()
            try? await Task.sleep(for: .milliseconds(4))
        }
        let c = view.counted, s = CACurrentMediaTime() - began, core = Core.shared
        var info = task_vm_info_data_t(), n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        _ = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }
        print(String(format: "SCRIPT memory %.0f MB, %d ticks at %.2f ms", Double(info.phys_footprint) / 1e6, core.ticked.0, core.ticked.1 / Double(max(core.ticked.0, 1)) * 1000))
        // (what the eye had of it: how many pictures the screen showed, how many it had to show twice, and how old they were)
        let seen = CanvasView.seen.withLock { $0 }.sorted { $0.1 < $1.1 }, gaps = zip(seen.dropFirst(), seen).map { $0.1 - $1.1 }
        let refresh = gaps.sorted().dropFirst(gaps.count / 2).first ?? 0, old = seen.map { $0.1 - $0.0 }.reduce(0, +) / Double(max(seen.count, 1))
        print(String(format: "SCRIPT seen %.1f a second, a refresh of %.2f ms, %d late, the worst gap %.1f ms, shown %.1f ms after it was begun", Double(seen.count) / s, refresh * 1000, gaps.filter { $0 > refresh * 1.5 }.count, (gaps.max() ?? 0) * 1000, old * 1000))
        print(String(format: "SCRIPT bench %@: %.1f frames/s, %.2f ms each, worst %.2f ms", how, Double(c.0) / s, c.1 / Double(max(c.0, 1)) * 1000, c.2 * 1000))
    }
}
#endif
