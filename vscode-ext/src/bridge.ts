/**
 * TCP relay on the login node.
 *
 * ofa --serve binds inside the compute node's internal network. VS
 * Code Chat / Copilot Chat runs on the user's laptop and expects a
 * laptop-side localhost URL. Bridging is a two-hop:
 *
 *   laptop:<PORT>  --[VS Code Remote-SSH auto-forward]-->
 *      login-node localhost:<PORT>  --[this relay]-->
 *         <node>:<remote-port>  =  ofa
 *
 * The relay runs inside the extension host with Node's `net` module, so
 * it needs no external tool (Kestrel login nodes no longer ship ncat)
 * and dies with the VS Code window instead of leaving an orphan holding
 * the port. It listens on loopback only; the remote-SSH forward
 * connects there.
 *
 * <PORT> stays fixed across allocations, so the user's laptop-side
 * chatLanguageModels.json (URL http://localhost:<PORT> + the stable
 * bearer token from $OFA_SCRATCH/.ofa_api_key) stays valid forever —
 * only the compute-node hostname changes per allocation, and this
 * relay absorbs that.
 */
import * as net from 'node:net';
import type { Logger } from './logger';
import type { OfaEndpoint } from './slurm';

/** A failed bind is often transient (a just-closed previous bridge's
 *  socket not yet released by the OS) rather than a real conflict, so
 *  retry a few times before giving up — bringUp()/tryAdopt() treat a
 *  bridge failure as non-fatal and never retry themselves. */
const BRIDGE_RETRY_ATTEMPTS = 5;
const BRIDGE_RETRY_DELAY_MS = 750;

export interface BridgeHandle {
    servers: net.Server[];
    sockets: Set<net.Socket>;
    /** Login-node port bound; same value the user's laptop-side
     *  chatLanguageModels.json points at. */
    localPort: number;
}

export async function startBridge(
    endpoint: OfaEndpoint,
    localPort: number,
    logger: Logger
): Promise<BridgeHandle> {
    let lastErr: Error | undefined;
    for (let attempt = 1; attempt <= BRIDGE_RETRY_ATTEMPTS; attempt++) {
        try {
            return await listenOnce(endpoint, localPort, logger);
        } catch (err) {
            lastErr = err instanceof Error ? err : new Error(String(err));
            if (attempt < BRIDGE_RETRY_ATTEMPTS) {
                logger.warn(
                    `bridge start attempt ${attempt}/${BRIDGE_RETRY_ATTEMPTS} failed ` +
                    `(${lastErr.message.split('\n')[0]}); retrying in ${BRIDGE_RETRY_DELAY_MS}ms`
                );
                await new Promise<void>((r) => setTimeout(r, BRIDGE_RETRY_DELAY_MS));
            }
        }
    }
    throw lastErr;
}

function listen(server: net.Server, port: number, host: string): Promise<void> {
    return new Promise<void>((resolve, reject) => {
        const onError = (err: Error) => reject(err);
        server.once('error', onError);
        server.listen({ port, host, exclusive: true }, () => {
            server.off('error', onError);
            resolve();
        });
    });
}

async function listenOnce(
    endpoint: OfaEndpoint,
    localPort: number,
    logger: Logger
): Promise<BridgeHandle> {
    const sockets = new Set<net.Socket>();
    const relay = (client: net.Socket) => {
        const upstream = net.connect(endpoint.port, endpoint.node);
        for (const s of [client, upstream]) {
            sockets.add(s);
            s.setNoDelay(true);
            s.on('close', () => sockets.delete(s));
        }
        client.on('error', () => upstream.destroy());
        upstream.on('error', (err) => {
            logger.warn(`bridge: ${endpoint.node}:${endpoint.port} ${err.message}`);
            client.destroy();
        });
        client.pipe(upstream);
        upstream.pipe(client);
    };

    const servers: net.Server[] = [];
    const v4 = net.createServer(relay);
    try {
        await listen(v4, localPort, '127.0.0.1');
    } catch (err) {
        const e = err as NodeJS.ErrnoException;
        throw new Error(
            `could not listen on 127.0.0.1:${localPort} (${e.code ?? e.message}). ` +
            `Another program or VS Code window may hold the port; ` +
            `set 'ofa.laptopSideBridgePort' to a different free port.`
        );
    }
    servers.push(v4);
    // The remote-SSH forward may connect to "localhost" as ::1.
    const v6 = net.createServer(relay);
    try {
        await listen(v6, localPort, '::1');
        servers.push(v6);
    } catch {
        v6.close();
    }
    for (const s of servers) {
        s.on('error', (err) => logger.warn(`bridge listener error: ${err.message}`));
    }
    logger.info(`bridge up: localhost:${localPort} -> ${endpoint.node}:${endpoint.port}`);
    return { servers, sockets, localPort };
}

export async function stopBridge(handle: BridgeHandle, logger: Logger): Promise<void> {
    logger.info(`stopping bridge (port ${handle.localPort})`);
    for (const s of handle.sockets) s.destroy();
    handle.sockets.clear();
    // close() resolves once the port is released, so a reconnect can rebind it straight away.
    await Promise.all(handle.servers.map((s) => new Promise<void>((resolve) => s.close(() => resolve()))));
}
