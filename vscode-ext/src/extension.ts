/**
 * OnField Assistant (ofa) — VS Code extension entry point.
 *
 * v0.1 case (a): Remote-SSH to Kestrel only. Auto-detects the Kestrel
 * host, spawns `salloc … srun … ofa --serve` on the login node,
 * parses the connection banner, registers a LanguageModelChatProvider
 * for the eight ofa modes, and health-probes the endpoint. When the
 * SLURM allocation expires, silently re-allocates and re-registers a
 * fresh provider — VS Code Chat's next request against the same
 * thread transparently lands on the new endpoint.
 *
 * See vscode-ext/README.md for the dev/build/debug loop.
 * PR 5 will add: adopt-existing-allocation on activate, autoconnect,
 * log-channel polish.
 */
import * as vscode from 'vscode';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { ChannelLogger, Logger } from './logger';
import { detectKestrel } from './kestrelDetector';
import { connect as slurmConnect, disconnect as slurmDisconnect, resolveOfaBin, OfaEndpoint, SlurmError, SlurmOptions } from './slurm';
import { registerOfaProvider, OfaProviderHandle } from './modelProvider';
import { HealthProbe } from './healthProbe';
import { adoptExistingAllocation } from './adoptExisting';
import { startBridge, stopBridge, BridgeHandle } from './bridge';

const COMMAND_IDS = {
    connect: 'ofa.connect',
    disconnect: 'ofa.disconnect',
    reallocate: 'ofa.reallocate',
    showLogs: 'ofa.showLogs',
    listModels: 'ofa.listModels',
    setLitellmKey: 'ofa.setLitellmKey'
} as const;

let statusBarItem: vscode.StatusBarItem | undefined;
let logChannel: vscode.OutputChannel | undefined;
let logger: Logger | undefined;

let currentEndpoint: OfaEndpoint | null = null;
/** True when currentEndpoint was adopted (started by another window or an earlier session).
 *  Automatic paths (health drop, window close) never scancel or replace an adopted job. */
let adopted = false;
let extContext: vscode.ExtensionContext | null = null;
/** workspaceState key for the job this workspace started; survives window reloads and SSH reconnects. */
const OWNED_JOB_KEY = 'ofa.ownedJobId';
/** Handle to the LanguageModelChatProvider registered once at activate().
 *  Its setEndpoint() is called on connect/disconnect to switch it between
 *  the connected and disconnected states. Keeping the registration alive
 *  the whole time is critical: Copilot Chat's picker caches the vendor
 *  list at startup and doesn't reliably re-scan when providers register
 *  later, so registering on-demand at connect time left the 8 models
 *  invisible in the dropdown even though they were discoverable via
 *  selectChatModels(). */
let providerHandle: OfaProviderHandle | null = null;
let healthProbe: HealthProbe | null = null;
/** ssh -L bridge on the login node. Fixed local port stays stable
 *  across allocations so the user's laptop-side chatLanguageModels.json
 *  doesn't need per-allocation edits. See src/bridge.ts. */
let currentBridge: BridgeHandle | null = null;
/** True while we're mid-silent-reconnect. Prevents overlapping
 *  reallocations if the probe fires again while the first is running. */
let reconnecting = false;

export function activate(context: vscode.ExtensionContext): void {
    extContext = context;
    logChannel = vscode.window.createOutputChannel('OnField Assistant');
    context.subscriptions.push(logChannel);
    logger = new ChannelLogger(logChannel);
    logger.info(`activated (v${context.extension.packageJSON.version})`);
    logger.info(`extension host: ${vscode.env.remoteName ?? 'local'}`);

    statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
    setStatus('disconnected');
    statusBarItem.show();
    context.subscriptions.push(statusBarItem);

    // Register the LanguageModelChatProvider IMMEDIATELY so Copilot
    // Chat sees our vendor during its startup scan. The provider
    // starts with a null endpoint; requests in that state return a
    // 'run OFA: Connect first' message to the chat pane. bringUp() /
    // tearDown() flip the endpoint on/off via providerHandle.setEndpoint().
    providerHandle = registerOfaProvider(logger);
    context.subscriptions.push({ dispose: () => providerHandle?.dispose() });

    context.subscriptions.push(
        vscode.commands.registerCommand(COMMAND_IDS.connect, connectCommand),
        vscode.commands.registerCommand(COMMAND_IDS.disconnect, disconnectCommand),
        vscode.commands.registerCommand(COMMAND_IDS.reallocate, reallocateCommand),
        vscode.commands.registerCommand(COMMAND_IDS.showLogs, () => logChannel?.show(true)),
        vscode.commands.registerCommand(COMMAND_IDS.listModels, listModelsCommand),
        vscode.commands.registerCommand(COMMAND_IDS.setLitellmKey, setLitellmKeyCommand)
    );

    // Post-activation, opportunistically adopt an existing allocation
    // from a previous session. If none exists (or the artifacts are
    // stale), maybeAutoConnect() runs the fresh-connect path IF the
    // user opted into ofa.autoConnectOnStartup. Both are best-effort
    // — we deliberately don't block activate() on them.
    void bootstrapConnection();
}

export async function deactivate(): Promise<void> {
    // VS Code awaits this (up to ~5s) before the extension host exits.
    // Best-effort scancel so we don't leak a SLURM allocation across
    // VS Code shutdowns; an adopted job may still be in use by another window.
    await tearDown({ silent: true }, !adopted);
}

// ---------------------------------------------------------------------------
// Bootstrap on activation: opportunistic adopt + optional autoconnect
// ---------------------------------------------------------------------------

/**
 * Runs shortly after activate(). Tries to silently adopt an existing
 * ofa-vscode SLURM allocation (avoids burning a queue wait on every
 * VS Code restart if the previous session left one running). If no
 * adoption target and ofa.autoConnectOnStartup is on, kicks off a
 * fresh silent connect. Otherwise stays quietly disconnected until
 * the user runs `OFA: Connect`.
 */
async function bootstrapConnection(): Promise<void> {
    if (!logger) return;
    const cfg = vscode.workspace.getConfiguration('ofa');

    // Adopt attempt is cheap (squeue + two file reads + one HTTP GET)
    // and non-Kestrel hosts are gated inside adoptExistingAllocation
    // by the required-env checks + squeue exec failing.
    if (vscode.env.remoteName === 'ssh-remote') {
        try {
            if (await tryAdopt({ silent: true }, true)) return;
        } catch (err) {
            logger.info(`bootstrap adopt threw: ${(err as Error).message}`);
        }
    }

    if (cfg.get<boolean>('autoConnectOnStartup', false)) {
        logger.info('autoConnectOnStartup=true; running fresh connect');
        await bringUp({ silent: true });
    }
}

/**
 * Attempt to adopt an existing ofa-vscode SLURM job. Returns true iff
 * we successfully wired up currentEndpoint + provider + probe.
 */
async function tryAdopt(flow: FlowOptions, onlyOwned = false): Promise<boolean> {
    if (!logger) return false;
    const cfg = vscode.workspace.getConfiguration('ofa');
    const adoptedEp = await adoptExistingAllocation(logger, cfg.get<boolean>('enableTools', true));
    if (!adoptedEp) return false;
    const owned = extContext?.workspaceState.get<string>(OWNED_JOB_KEY) === adoptedEp.jobId;
    if (onlyOwned && !owned) {
        logger.info(`adopt: job ${adoptedEp.jobId} was not started from this workspace; leaving it alone`);
        return false;
    }
    const healthIntervalSec = cfg.get<number>('healthProbeIntervalSeconds', 30);

    // A busy bridge port means another VS Code window is already using this job; leave it to that window.
    let bridge: BridgeHandle | null = null;
    try {
        bridge = await startBridge(adoptedEp, cfg.get<number>('laptopSideBridgePort', 49643), logger);
    } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger.info(`adopt: job ${adoptedEp.jobId} looks in use by another window (${msg.split('\n')[0]}); not adopting`);
        if (!flow.silent) {
            void vscode.window.showInformationMessage(
                `OFA: job ${adoptedEp.jobId} is in use by another VS Code window. Use OFA from that window, or disconnect it there first.`
            );
        }
        return false;
    }

    currentEndpoint = adoptedEp;
    adopted = !owned;
    currentBridge = bridge;
    providerHandle?.setEndpoint(adoptedEp);
    healthProbe = new HealthProbe({
        baseUrl: adoptedEp.baseUrl,
        token: adoptedEp.token,
        intervalMs: Math.max(5, healthIntervalSec) * 1000,
        onDrop: () => void handleEndpointDrop(),
        logger
    });
    healthProbe.start();
    setStatus('connected');
    const notice = `OFA adopted existing allocation: ${adoptedEp.node}:${adoptedEp.port} (job ${adoptedEp.jobId}).`;
    if (flow.silent) {
        logger.info(notice);
    } else {
        void vscode.window.showInformationMessage(notice);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Command handlers
// ---------------------------------------------------------------------------

async function connectCommand(): Promise<void> {
    if (!logger) return;
    if (currentEndpoint) {
        void vscode.window.showInformationMessage(
            `OFA already connected: ${currentEndpoint.node}:${currentEndpoint.port} (job ${currentEndpoint.jobId}). Run OFA: Disconnect first, or OFA: Re-allocate to swap.`
        );
        return;
    }
    // Prefer adoption over a fresh salloc so users don't burn a
    // queue wait if a prior allocation is still alive.
    if (await tryAdopt({ silent: false })) return;
    await bringUp({ silent: false });
}

async function disconnectCommand(): Promise<void> {
    if (!logger) return;
    if (!currentEndpoint) {
        void vscode.window.showInformationMessage('OFA is not connected.');
        return;
    }
    const jobId = currentEndpoint.jobId;
    await tearDown({ silent: false });
    void vscode.window.showInformationMessage(`OFA disconnected; SLURM job ${jobId} released.`);
}

async function reallocateCommand(): Promise<void> {
    if (currentEndpoint) await tearDown({ silent: true });
    await bringUp({ silent: false });
}

// ---------------------------------------------------------------------------
// Shared bring-up / tear-down (used by user commands AND the silent-
// reconnect flow triggered by the health probe).
// ---------------------------------------------------------------------------

interface FlowOptions {
    /** When true, suppress user-facing progress notifications. Errors
     *  are still surfaced. */
    silent: boolean;
}

async function bringUp(flow: FlowOptions): Promise<void> {
    if (!logger) return;
    const cfg = vscode.workspace.getConfiguration('ofa');
    const pattern = cfg.get<string>('kestrelHostnamePattern', '^(kl\\d+|kestrel|x\\d+c\\d+s\\d+b\\d+n\\d+)$');

    const probe = await detectKestrel(pattern);
    if (!probe.isKestrel) {
        logger.warn(`Kestrel probe failed: ${probe.reason}`);
        void vscode.window.showErrorMessage(
            `OFA: Connect refused — ${probe.reason}. This build only supports the Remote-SSH-to-Kestrel path (case a); case b lands in a later release.`
        );
        return;
    }
    logger.info(`Kestrel probe OK on '${probe.hostname}'`);

    let ofaBinPath: string;
    try {
        ofaBinPath = await resolveOfaBin(cfg.get<string>('ofaBinPath', ''), logger);
    } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger.error(msg);
        setStatus('disconnected');
        void vscode.window.showErrorMessage(`OFA: ${msg}`, 'Show logs').then((choice) => {
            if (choice === 'Show logs') logChannel?.show(true);
        });
        return;
    }

    const backend = cfg.get<string>('backend', 'ollama');
    // In litellm mode the model id is gateway-specific and can't be a fixed
    // enum, so it comes from the free-text ofa.litellmModel setting; local
    // (ollama) mode uses the ofa.model enum. In vllm mode the served model
    // comes from the vLLM endpoint file.
    const effectiveModel = backend === 'litellm'
        ? cfg.get<string>('litellmModel', '')
        : backend === 'vllm' ? '' : cfg.get<string>('model', '');

    // Scheduler defaults are intentionally empty here: an unset value means
    // "don't pass OFA_PARTITION/etc.", so bin/ofa resolves it from site.toml
    // ([scheduler].*) or its built-in Kestrel fallback. This keeps site.toml
    // the single source of truth on ported installs while leaving Kestrel
    // (no site.toml -> bin/ofa's debug/00:30:00/gpu:1 fallback) unchanged.
    const opts: SlurmOptions = {
        account: cfg.get<string>('slurm.account', ''),
        partition: cfg.get<string>('slurm.partition', ''),
        walltime: cfg.get<string>('slurm.walltime', ''),
        gres: cfg.get<string>('slurm.gres', ''),
        enableTools: cfg.get<boolean>('enableTools', true),
        model: effectiveModel,
        backend,
        litellmBaseUrl: cfg.get<string>('litellm.baseUrl', ''),
        ofaBinPath
    };
    const healthIntervalSec = cfg.get<number>('healthProbeIntervalSeconds', 30);

    setStatus('connecting');
    try {
        const runConnect = () => slurmConnect(opts, logger!);
        const endpoint = flow.silent
            ? await runConnect()
            : await vscode.window.withProgress(
                {
                    location: vscode.ProgressLocation.Notification,
                    title: `OFA: allocating SLURM job (${opts.partition}, ${opts.walltime})…`,
                    cancellable: false
                },
                runConnect
            );

        currentEndpoint = endpoint;
        adopted = false;
        void extContext?.workspaceState.update(OWNED_JOB_KEY, endpoint.jobId);
        providerHandle?.setEndpoint(endpoint);
        // Start the login-node ssh -L bridge so the user's laptop-side
        // chatLanguageModels.json (pointed at http://localhost:<port>)
        // reaches this allocation. Errors surface as a warning toast
        // but don't tear down the connection — the LanguageModelChatProvider
        // path still works even without the bridge.
        try {
            const bridgePort = cfg.get<number>('laptopSideBridgePort', 49643);
            currentBridge = await startBridge(endpoint, bridgePort, logger);
            logger.info(`bridge ready: laptop:${bridgePort} -> ${endpoint.node}:${endpoint.port}`);
        } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            logger.error(`bridge failed: ${msg}`);
            void vscode.window.showWarningMessage(
                `OFA: login-node bridge failed — chatLanguageModels.json path unavailable. Provider path in the picker still works. Details in the log.`,
                'Show logs'
            ).then((choice) => {
                if (choice === 'Show logs') logChannel?.show(true);
            });
        }
        healthProbe = new HealthProbe({
            baseUrl: endpoint.baseUrl,
            token: endpoint.token,
            intervalMs: Math.max(5, healthIntervalSec) * 1000,
            onDrop: () => void handleEndpointDrop(),
            logger
        });
        healthProbe.start();

        setStatus('connected');
        const bridgeInfo = currentBridge
            ? ` Point your laptop's chatLanguageModels.json at http://localhost:${currentBridge.localPort}/v1/chat/completions, then use Chat: Manage Language Models → gear → Update API Key to paste the bearer token (the JSON apiKey is only a hint).`
            : '';
        const notice = `OFA connected: ${endpoint.node}:${endpoint.port} (job ${endpoint.jobId}).${bridgeInfo}`;
        if (flow.silent) {
            logger.info(notice);
        } else {
            void vscode.window.showInformationMessage(notice);
        }
    } catch (err) {
        const isSlurm = err instanceof SlurmError;
        const msg = isSlurm ? err.message : (err instanceof Error ? err.message : String(err));
        logger.error(`connect failed: ${msg}`);
        if (isSlurm && err.stderrTail) {
            logger.error(`stderr tail:\n${err.stderrTail}`);
        }
        setStatus('disconnected');
        // Even in silent mode, surface hard failures — the user's
        // chat is broken until they see this.
        void vscode.window.showErrorMessage(`OFA: connect failed — ${msg}`, 'Show logs').then((choice) => {
            if (choice === 'Show logs') logChannel?.show(true);
        });
    }
}

async function tearDown(flow: FlowOptions, release = true): Promise<void> {
    if (!logger) return;
    // Clear the endpoint on the still-registered provider FIRST so
    // any in-flight request lands on the 'not connected' branch
    // rather than a stale endpoint. We deliberately do NOT dispose
    // the provider itself — keeping it registered lets the 8 models
    // stay in Copilot Chat's picker even while disconnected, which
    // is the whole point of the activate-time registration.
    providerHandle?.setEndpoint(null);
    if (currentBridge) {
        try {
            await stopBridge(currentBridge, logger);
        } catch (err) {
            logger.warn(`stopBridge error (continuing): ${(err as Error).message}`);
        }
        currentBridge = null;
    }
    if (healthProbe) {
        healthProbe.stop();
        healthProbe = null;
    }
    if (currentEndpoint) {
        const endpoint = currentEndpoint;
        if (!flow.silent) setStatus('disconnecting');
        if (!release) {
            logger.info(`detached from job ${endpoint.jobId} (left running)`);
            currentEndpoint = null;
        } else {
            try {
                await slurmDisconnect(endpoint, logger);
                logger.info(`disconnected: job ${endpoint.jobId} released`);
            } catch (err) {
                const msg = err instanceof Error ? err.message : String(err);
                logger.error(`disconnect error (allocation may already be released): ${msg}`);
            } finally {
                currentEndpoint = null;
                if (extContext?.workspaceState.get<string>(OWNED_JOB_KEY) === endpoint.jobId) {
                    await extContext.workspaceState.update(OWNED_JOB_KEY, undefined);
                }
            }
        }
        adopted = false;
    }
    if (!flow.silent) setStatus('disconnected');
}

// ---------------------------------------------------------------------------
// Silent reconnect (triggered by the HealthProbe onDrop callback)
// ---------------------------------------------------------------------------

/**
 * The probe fired — endpoint appears dead. If the user opted for
 * silent reconnect (default), tear down and bring back up without a
 * modal; toast the outcome. Otherwise show a modal asking permission.
 */
async function handleEndpointDrop(): Promise<void> {
    if (!logger) return;
    if (reconnecting) {
        logger.info('handleEndpointDrop skipped: already reconnecting');
        return;
    }
    reconnecting = true;
    try {
        const cfg = vscode.workspace.getConfiguration('ofa');
        const silent = cfg.get<boolean>('silentReconnect', true);
        const previousJobId = currentEndpoint?.jobId;

        if (adopted) {
            // Not ours to cancel or replace: another window may own it, or it simply expired.
            await tearDown({ silent: true }, false);
            setStatus('disconnected');
            void vscode.window.showInformationMessage(
                `OFA: job ${previousJobId ?? '?'} (started elsewhere) stopped responding; this window is now disconnected. Run OFA: Connect to start a new session.`
            );
            return;
        }

        if (!silent) {
            const choice = await vscode.window.showWarningMessage(
                `OFA endpoint stopped responding (job ${previousJobId ?? '?'} likely expired). Re-allocate?`,
                { modal: false },
                'Re-allocate', 'Disconnect'
            );
            if (choice !== 'Re-allocate') {
                await tearDown({ silent: false });
                return;
            }
        } else {
            void vscode.window.showInformationMessage(
                `OFA endpoint dropped (job ${previousJobId ?? '?'}); re-allocating…`
            );
        }

        await tearDown({ silent: true });
        await bringUp({ silent: true });

        if (currentEndpoint) {
            const msg = `OFA reconnected (new job ${currentEndpoint.jobId}, node ${currentEndpoint.node}).`;
            logger.info(msg);
            void vscode.window.showInformationMessage(msg);
        }
    } finally {
        reconnecting = false;
    }
}

// ---------------------------------------------------------------------------
// Status bar
// ---------------------------------------------------------------------------

function setStatus(state: 'disconnected' | 'connecting' | 'connected' | 'disconnecting'): void {
    if (!statusBarItem) return;
    switch (state) {
        case 'disconnected':
            statusBarItem.text = '$(circle-slash) OFA: disconnected';
            statusBarItem.tooltip = 'Click to run OFA: Connect';
            statusBarItem.command = COMMAND_IDS.connect;
            break;
        case 'connecting':
            statusBarItem.text = '$(sync~spin) OFA: connecting…';
            statusBarItem.tooltip = 'Click to show OFA logs';
            statusBarItem.command = COMMAND_IDS.showLogs;
            break;
        case 'connected':
            if (currentEndpoint) {
                statusBarItem.text = `$(rocket) OFA: ${currentEndpoint.node}:${currentEndpoint.port}`;
                statusBarItem.tooltip = `Job ${currentEndpoint.jobId} — click to run OFA: Disconnect`;
            } else {
                statusBarItem.text = '$(rocket) OFA: connected';
                statusBarItem.tooltip = 'Click to run OFA: Disconnect';
            }
            statusBarItem.command = COMMAND_IDS.disconnect;
            break;
        case 'disconnecting':
            statusBarItem.text = '$(sync~spin) OFA: disconnecting…';
            statusBarItem.tooltip = 'Click to show OFA logs';
            statusBarItem.command = COMMAND_IDS.showLogs;
            break;
    }
}

// ---------------------------------------------------------------------------
// Diagnostic: has our LanguageModelChatProvider actually been seen by
// VS Code Chat / Copilot Chat? Run OFA: List Registered Models to find
// out. If length is 0, either registration failed OR the picker's
// selectChatModels filter is hiding us. If length is 8, registration
// worked and the missing-in-picker case is a Manage-Language-Models
// opt-in issue on the user's side.
// ---------------------------------------------------------------------------

async function listModelsCommand(): Promise<void> {
    if (!logger) return;
    try {
        const models = await vscode.lm.selectChatModels({ vendor: 'ofa' });
        logger.info(`selectChatModels({vendor:"ofa"}) returned ${models.length} models`);
        for (const m of models) {
            logger.info(`  - id=${m.id} name=${m.name} vendor=${m.vendor} family=${m.family}`);
        }
        const allModels = await vscode.lm.selectChatModels();
        logger.info(`selectChatModels() [all vendors] returned ${allModels.length} models`);
        for (const m of allModels) {
            logger.info(`  * vendor=${m.vendor} id=${m.id} name=${m.name}`);
        }
        void vscode.window.showInformationMessage(
            `OFA provider models: ${models.length}. Total across all vendors: ${allModels.length}. See logs.`,
            'Show logs'
        ).then((choice) => {
            if (choice === 'Show logs') logChannel?.show(true);
        });
    } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger.error(`listModelsCommand failed: ${msg}`);
        void vscode.window.showErrorMessage(`OFA: List Models failed — ${msg}`);
    }
}

/**
 * Prompt for the LiteLLM API key and write it to the 0600 file that
 * ofa reads on the node ($OFA_SCRATCH/.ofa_litellm_key). The extension
 * host runs on the Kestrel login node (Remote-SSH), so this writes the
 * key directly to that node's filesystem — the key is never stored in
 * VS Code settings (plaintext, syncable) nor kept on the client. The
 * input box uses password mode so the key isn't shown or logged.
 */
async function setLitellmKeyCommand(): Promise<void> {
    const key = await vscode.window.showInputBox({
        prompt: 'LiteLLM API key (written to $OFA_SCRATCH/.ofa_litellm_key on this node, chmod 600; never stored in VS Code settings)',
        password: true,
        ignoreFocusOut: true,
        placeHolder: 'paste key — it will not be displayed',
    });
    if (!key) {
        void vscode.window.showInformationMessage('OFA: LiteLLM key unchanged (no input).');
        return;
    }
    const scratch = process.env.OFA_SCRATCH
        ?? path.join('/scratch', process.env.USER ?? os.userInfo().username);
    const keyPath = path.join(scratch, '.ofa_litellm_key');
    try {
        // Write with 0600 from the start (mode on open), then chmod to be
        // certain even if a prior file existed with looser perms.
        fs.writeFileSync(keyPath, key, { mode: 0o600 });
        fs.chmodSync(keyPath, 0o600);
        logger?.info(`wrote LiteLLM key to ${keyPath} (mode 600)`);
        void vscode.window.showInformationMessage(
            `OFA: LiteLLM key saved to ${keyPath} (chmod 600). ` +
            `Run "OFA: Disconnect" then "OFA: Connect" to use it.`);
    } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger?.error(`setLitellmKeyCommand failed: ${msg}`);
        void vscode.window.showErrorMessage(
            `OFA: could not write ${keyPath} — ${msg}`);
    }
}

