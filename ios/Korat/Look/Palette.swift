import SwiftUI
import UIKit

/// The app's colours, as `app/src/brand.rs` has them: graphite and silver, and green for what is alive and nothing else.
/// (Of no thread: SwiftUI works them out on the one it draws on.)
nonisolated enum P {
    static let ground = of(0x171C23, 0xE9EDF1)
    static let card = of(0x252C35, 0xF4F6F8)
    static let tile = of(0x343D47, 0xFFFFFF)
    static let well = of(0x262D36, 0xEDF0F4)
    static let raise = of(0x46515D, 0xDDE3E9)
    static let text = of(0xE9EDF1, 0x2B333D)
    static let sub = of(0xB3BDC7, 0x56616D)
    static let dim = of(0x8E99A5, 0x5C6773)
    static let solid = of(0xE9EDF1, 0x343D47)
    static let onSolid = of(0x262D36, 0xF4F6F8)
    static let eye = of(0xA9D46A, 0x4C7A12)
    static let amber = of(0xE2B45C, 0x93610A)
    static let red = of(0xF0938C, 0xB3372F)
    static let block = of(0x5F6C7A, 0xB4BEC8)
    static let track = of(0x4A5562, 0xC3CBD3)
    /// The thin line around what has round corners, and the one between two parts.
    static let line = Color(uiColor: UIColor { $0.userInterfaceStyle == .light ? rgb(0x2B333D, 0.20) : rgb(0xE9EDF1, 0.17) })
    static let divider = Color(uiColor: UIColor { $0.userInterfaceStyle == .light ? rgb(0x2B333D, 0.12) : rgb(0xE9EDF1, 0.11) })

    static let corner: CGFloat = 10

    private static func of(_ dark: UInt32, _ light: UInt32) -> Color { Color(uiColor: UIColor { rgb($0.userInterfaceStyle == .light ? light : dark) }) }
}

nonisolated func rgb(_ v: UInt32, _ alpha: CGFloat = 1) -> UIColor {
    UIColor(red: CGFloat(v >> 16 & 255) / 255, green: CGFloat(v >> 8 & 255) / 255, blue: CGFloat(v & 255) / 255, alpha: alpha)
}

nonisolated extension Color {
    /// `#rrggbb`, as the core writes one.
    init?(hex: String) {
        var s = hex.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("#") { s.removeFirst() }
        if s.count == 3 { s = s.map { "\($0)\($0)" }.joined() }
        guard s.count == 6 || s.count == 8, let v = UInt32(s.prefix(6), radix: 16) else { return nil }
        self.init(uiColor: rgb(v))
    }

    var hex: String {
        var (r, g, b, a) = (CGFloat(0), CGFloat(0), CGFloat(0), CGFloat(0))
        UIColor(self).getRed(&r, green: &g, blue: &b, alpha: &a)
        let c = { (v: CGFloat) in Int((min(max(v, 0), 1) * 255).rounded()) }
        return String(format: "#%02x%02x%02x", c(r), c(g), c(b))
    }
}
