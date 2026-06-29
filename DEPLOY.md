# Deploying on DigitalOcean

This runs two containers on a single Droplet: **IB Gateway** (keeps your IBKR
session alive) and the **algo** loop that connects to it over a private docker
network. The gateway's API port is never exposed to the internet.

## 1. Create the Droplet
- Basic Droplet, Ubuntu 24.04, 2 GB RAM minimum (IB Gateway is a JVM app).
- Add your SSH key. Do **not** enable password login.
- Region near IBKR's servers (US East is a reasonable default).

## 2. Lock it down (before anything else)
```bash
ssh root@YOUR_DROPLET_IP
ufw default deny incoming
ufw allow OpenSSH
ufw enable                      # only SSH is open; the IB API port stays internal
adduser trader && usermod -aG sudo trader   # don't run as root day-to-day
```

## 3. Install Docker
```bash
curl -fsSL https://get.docker.com | sh
usermod -aG docker trader
```

## 4. Ship the code
From your laptop (the .env never leaves your control; it's git-ignored):
```bash
rsync -av --exclude '.env' --exclude '__pycache__' ./ trader@YOUR_DROPLET_IP:~/algotrader/
scp .env trader@YOUR_DROPLET_IP:~/algotrader/.env   # secrets, transferred directly
```
(Or use a private git repo — just never commit `.env`.)

## 5. Configure secrets
On the Droplet, `cp .env.example .env` and fill it in (IBKR login, Finviz token).
Keep `TRADING_MODE=paper`, `READ_ONLY_API=yes`, and `ALLOW_LIVE_ORDERS=false`
for the first run.

## 6. Launch (paper, dry-run)
```bash
cd ~/algotrader
docker compose up -d --build
docker compose logs -f algo        # watch it screen + simulate orders
```
You should see `DRY_RUN` lines and the Finviz→Zacks→IBKR cycle. Nothing is sent.

## 7. The staged path to real orders
Flip ONE lock at a time, watching logs between each:
1. **Paper, real orders at the gateway:** set `READ_ONLY_API=no` and
   `ALLOW_LIVE_ORDERS=true` while keeping `TRADING_MODE=paper` / `IBKR_PORT=4002`.
   Now it places *paper* orders — real order flow, fake money. Run it for days.
2. **Live:** only after step 1 behaves, set `TRADING_MODE=live` and
   `IBKR_PORT=4001`. This is real money. The kill-switch
   (`max_daily_loss_pct`, `max_open_positions`) is your backstop — tune it first.

## Operational gotchas (IBKR-specific)
- **2FA:** live IBKR logins require IBKR Mobile 2FA. IBC can handle the daily
  restart, but plan for re-auth prompts; check the gnzsnz/ib-gateway docs.
- **Daily restart:** IBKR force-logs-out once a day. `AUTO_RESTART_TIME` handles
  it; your loop's try/except reconnects on the next cycle.
- **One session per account:** you can't be logged into TWS elsewhere with the
  same account while the gateway runs.
- **Wire your licensed Zacks feed** into `run_screen_loop()` before relying on
  the rank filter in production (the shipped code uses MockZacks).

## Secrets hygiene
`.env` is git-ignored and docker-ignored. Don't paste tokens into Dockerfiles,
compose files, or logs. For a hardened setup, use Docker secrets or a managed
secrets store and inject at runtime.
