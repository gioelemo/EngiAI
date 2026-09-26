//
//  TerminalLauncher.swift
//  EngiAI
//
//  Runs shell scripts in a new Terminal window.
//

import Foundation
import AppKit

/// Opens a generated script in Terminal.
///
/// Scripts are handed over as documents rather than driven with AppleScript: Apple Events
/// would need the automation entitlement plus a TCC approval that resets whenever an
/// ad-hoc signature changes, while opening a document needs neither.
enum TerminalLauncher {

    private static let terminalURL = URL(fileURLWithPath: "/System/Applications/Utilities/Terminal.app")

    /// Writes `script` to an executable file and opens it with Terminal.
    ///
    /// - Parameter filePrefix: Identifies this kind of script so older copies can be swept.
    static func run(script: String, filePrefix: String) async throws {
        let directory = FileManager.default.temporaryDirectory

        // Terminal ignores a request to open a document it already has open, so a fixed
        // filename would mean only the first run of a session did anything. Give each run
        // its own file and sweep the previous ones — by this point they have already
        // exec'd into their real command, so removing them disturbs nothing.
        if let existing = try? FileManager.default.contentsOfDirectory(atPath: directory.path) {
            for name in existing where name.hasPrefix(filePrefix) {
                try? FileManager.default.removeItem(at: directory.appendingPathComponent(name))
            }
        }

        let scriptURL = directory
            .appendingPathComponent("\(filePrefix)\(UUID().uuidString.prefix(8)).command")

        try script.write(to: scriptURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)

        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true
        let terminal = try await NSWorkspace.shared.open(
            [scriptURL],
            withApplicationAt: terminalURL,
            configuration: configuration
        )

        // An accessory app usually cannot activate another app implicitly, which would
        // leave the new window buried behind whatever is in front.
        terminal.activate()
    }

    /// Wraps a value in single quotes so the shell treats it as one literal argument.
    static func shellQuoted(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Escapes a shell command for embedding in an AppleScript string literal.
    static func appleScriptQuoted(_ value: String) -> String {
        value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }
}
