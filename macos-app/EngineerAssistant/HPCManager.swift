//
//  HPCManager.swift
//  EngiAI
//
//  Wraps the repository's HPC setup scripts: the local Euler broker installer and the
//  cluster-side environment setup.
//

import Foundation
import AppKit

enum HPCError: LocalizedError {
    case installerMissing(URL)
    case remoteScriptMissing(URL)
    case authorizationCancelled
    case installFailed(String)

    var errorDescription: String? {
        switch self {
        case .installerMissing(let url):
            return "The broker installer was not found at:\n\(url.path)\n\nCheck that the project folder points at your engineer-assistant checkout."
        case .remoteScriptMissing(let url):
            return "The cluster setup script was not found at:\n\(url.path)\n\nCheck that the project folder points at your engineer-assistant checkout."
        case .authorizationCancelled:
            return "Administrator authorization was cancelled, so nothing was changed."
        case .installFailed(let output):
            return output.isEmpty ? "The broker installer failed." : output
        }
    }
}

/// Outcome of a non-interactive SSH probe against the cluster login node.
enum ClusterReachability: Sendable, Equatable {
    case reachable
    case authenticationFailed
    case hostKeyUnknown
    case hostKeyChanged
    case hostNotFound
    case connectionRefused
    case timedOut
    case failed(String)

    var isConnected: Bool {
        if case .reachable = self { return true }
        return false
    }

    /// Short text for the menu row.
    var summary: String {
        switch self {
        case .reachable:            return "connected"
        case .authenticationFailed: return "reachable, key rejected"
        case .hostKeyUnknown:       return "host key not trusted yet"
        case .hostKeyChanged:       return "host key changed"
        case .hostNotFound:         return "host not found"
        case .connectionRefused:    return "connection refused"
        case .timedOut:             return "timed out"
        case .failed:               return "failed"
        }
    }

    /// What to tell the user they can do about it.
    var advice: String {
        switch self {
        case .reachable:
            return "SSH to the cluster succeeded using your own keys."
        case .authenticationFailed:
            return "The login node answered but rejected your key. Add your public key to ~/.ssh/authorized_keys on the cluster, or check that the right key is loaded in your agent."
        case .hostKeyUnknown:
            return "The host is not in your known_hosts yet. The check never accepts a new host key on your behalf — connect once with “Set Up Cluster Environment…” or `ssh` in Terminal and accept it."
        case .hostKeyChanged:
            return "The host key does not match the one recorded in known_hosts. This can mean the cluster was rebuilt, or that something is intercepting the connection. Verify before removing the old entry."
        case .hostNotFound:
            return "The hostname could not be resolved. Check the spelling, and whether this network or VPN can see the cluster."
        case .connectionRefused:
            return "Nothing is listening on port 22. The host resolved but is not accepting SSH."
        case .timedOut:
            return "No response before the timeout. The cluster may be unreachable from this network, or require a VPN."
        case .failed(let detail):
            return detail.isEmpty ? "SSH failed for an unrecognised reason." : detail
        }
    }

    var condition: ServiceState.Condition {
        isConnected ? .healthy : .unhealthy
    }
}

struct HPCManager {

    static let eulerUserDefaultsKey = "EulerUsername"
    static let eulerHostDefaultsKey = "EulerHost"
    static let defaultEulerHost = "euler.ethz.ch"

    private static let brokerServiceLabel = "ch.ethz.ideal.engiai-hpc-broker"
    private static let brokerDaemonPath = "/Library/LaunchDaemons/ch.ethz.ideal.engiai-hpc-broker.plist"

    /// The engineer-assistant checkout the scripts live in.
    let projectDirectory: URL

    var installerURL: URL {
        projectDirectory.appendingPathComponent("scripts/install_hpc_broker_macos.sh")
    }

    var remoteSetupURL: URL {
        projectDirectory.appendingPathComponent("scripts/setup_engiopt_remote.sh")
    }

    // MARK: - Broker Status

    /// Whether the broker's LaunchDaemon has been installed on this Mac.
    var isBrokerInstalled: Bool {
        FileManager.default.fileExists(atPath: Self.brokerDaemonPath)
    }

    /// Whether launchd currently has the broker service loaded.
    func isBrokerLoaded() async -> Bool {
        let result = await DockerManager.runProcess(
            executableURL: URL(fileURLWithPath: "/bin/launchctl"),
            arguments: ["print", "system/\(Self.brokerServiceLabel)"],
            workingDirectory: nil,
            environment: ProcessInfo.processInfo.environment
        )
        return result.succeeded
    }

    // MARK: - Local Broker Install

    /// The exact privileged command, so it can be shown before anything is authorized.
    ///
    /// No `sudo`: AppleScript's `with administrator privileges` already runs the command
    /// as root, which satisfies the installer's own root check.
    func installCommand(eulerUser: String) -> String {
        "\(TerminalLauncher.shellQuoted(installerURL.path)) --euler-user \(TerminalLauncher.shellQuoted(eulerUser))"
    }

    /// Matches the installer's own validation, so a bad value is rejected before the
    /// administrator prompt rather than after it.
    static func isValidEulerUser(_ value: String) -> Bool {
        !value.isEmpty && value.range(of: "^[A-Za-z0-9_-]+$", options: .regularExpression) != nil
    }

    /// Runs the broker installer as root behind the system authorization prompt.
    @discardableResult
    func installBroker(eulerUser: String) async throws -> String {
        guard FileManager.default.isReadableFile(atPath: installerURL.path) else {
            throw HPCError.installerMissing(installerURL)
        }

        let command = installCommand(eulerUser: eulerUser)
        let source = "do shell script \"\(TerminalLauncher.appleScriptQuoted(command))\" with administrator privileges"

        // Spawned as a subprocess rather than run through NSAppleScript so the installer,
        // which creates a user and bootstraps a daemon, cannot block the main thread.
        let result = await DockerManager.runProcess(
            executableURL: URL(fileURLWithPath: "/usr/bin/osascript"),
            arguments: ["-e", source],
            workingDirectory: projectDirectory,
            environment: ProcessInfo.processInfo.environment
        )

        if result.succeeded {
            return result.standardOutput.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        // -128 is the AppleScript "user cancelled" code from the authorization dialog.
        if result.standardError.contains("-128") {
            throw HPCError.authorizationCancelled
        }
        throw HPCError.installFailed(result.message)
    }

    // MARK: - Connectivity

    /// Probes SSH to the login node without ever blocking on a prompt.
    ///
    /// `BatchMode=yes` makes ssh fail rather than ask for a password, and
    /// `StrictHostKeyChecking=yes` means an unknown host is reported instead of being
    /// silently added to known_hosts — a menu command should not decide to trust a new
    /// host key on the user's behalf. Together with `ConnectTimeout` this is guaranteed to
    /// terminate, which matters because it runs from the menu.
    ///
    /// Note this tests *your* SSH access. The broker authenticates as `_engiai_hpc` with a
    /// root-owned key, which cannot be exercised without elevating.
    func checkConnection(user: String, host: String, timeout: Int = 8) async -> ClusterReachability {
        let result = await DockerManager.runProcess(
            executableURL: URL(fileURLWithPath: "/usr/bin/ssh"),
            arguments: [
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes",
                "-o", "NumberOfPasswordPrompts=0",
                "-o", "ConnectTimeout=\(timeout)",
                "\(user)@\(host)",
                "echo \(Self.successToken)"
            ],
            workingDirectory: nil,
            environment: ProcessInfo.processInfo.environment
        )

        return Self.classify(
            succeeded: result.succeeded,
            standardOutput: result.standardOutput,
            standardError: result.standardError,
            fallbackDetail: result.message
        )
    }

    /// Token echoed by the remote command, proving we got a shell and not just a socket.
    static let successToken = "engiai-ok"

    /// Maps ssh's exit status and output onto an outcome.
    ///
    /// Deliberately separate from running the process: this is pattern matching against
    /// another tool's human-readable stderr, which is the part most likely to rot when
    /// OpenSSH rewords a message, so it needs to be testable against captured output.
    static func classify(
        succeeded: Bool,
        standardOutput: String,
        standardError: String,
        fallbackDetail: String = ""
    ) -> ClusterReachability {
        if succeeded, standardOutput.contains(successToken) {
            return .reachable
        }

        let output = (standardError + "\n" + standardOutput).lowercased()

        // Order matters: a changed host key prints the generic "host key verification
        // failed" line too, so the specific case has to be tested first.
        if output.contains("remote host identification has changed") {
            return .hostKeyChanged
        }
        if output.contains("host key verification failed")
            || output.contains("no matching host key")
            || output.contains("host key is known for") {
            return .hostKeyUnknown
        }
        if output.contains("could not resolve hostname")
            || output.contains("nodename nor servname") {
            return .hostNotFound
        }
        if output.contains("connection refused") {
            return .connectionRefused
        }
        if output.contains("timed out") {
            return .timedOut
        }
        if output.contains("permission denied") || output.contains("publickey") {
            return .authenticationFailed
        }
        return .failed(fallbackDetail)
    }

    // MARK: - Cluster Environment

    /// Copies the cluster setup script to the login node and runs it there, in Terminal.
    ///
    /// Deliberately a convenience wrapper: the SSH session is the user's, so credentials,
    /// host keys and any prompts stay with ssh rather than being handled by this app.
    func openClusterSetup(user: String, host: String) async throws {
        guard FileManager.default.isReadableFile(atPath: remoteSetupURL.path) else {
            throw HPCError.remoteScriptMissing(remoteSetupURL)
        }

        let target = "\(user)@\(host)"
        let script = """
        #!/bin/bash
        set -e
        echo "Copying setup_engiopt_remote.sh to \(target) …"
        scp \(TerminalLauncher.shellQuoted(remoteSetupURL.path)) \(TerminalLauncher.shellQuoted("\(target):~/setup_engiopt_remote.sh"))
        echo "Running it on \(target) — this can take a while."
        exec ssh -t \(TerminalLauncher.shellQuoted(target)) 'bash ~/setup_engiopt_remote.sh'

        """

        try await TerminalLauncher.run(script: script, filePrefix: "EngiAI-hpc-")
    }
}
