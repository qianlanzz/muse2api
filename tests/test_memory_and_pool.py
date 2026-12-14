"""Offline tests for Tier 1 memory hardening and Tier 2 warm context pool / adaptive polling.

Run: python tests/test_memory_and_pool.py
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
import engine as engine_mod  # noqa: E402
from engine import MuseEngine  # noqa: E402


class FakeBrowser:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_id = 0
        self.created_contexts: list[dict | None] = []
        self.disposed_contexts: list[str] = []
        self.closed = False

    def send(self, method, params=None):
        if method == "Target.createBrowserContext":
            with self.lock:
                self.next_id += 1
                ctx_id = f"ctx-{self.next_id}"
                self.created_contexts.append(params)
                return {"result": {"browserContextId": ctx_id}}
        if method == "Target.createTarget":
            return {"result": {"targetId": f"target-{params['browserContextId']}"}}
        if method == "Target.disposeBrowserContext":
            with self.lock:
                self.disposed_contexts.append(params["browserContextId"])
            return {"result": {}}
        return {"result": {}}

    def close(self):
        self.closed = True


class FakeRelay:
    def __init__(self, proxy):
        self.proxy = proxy
        self.url = "http://127.0.0.1:9999"
        self.closed = False

    def close(self):
        self.closed = True


class FakePage:
    def __init__(self, ws_url, timeout=180):
        self.ws_url = ws_url
        self.timeout = timeout
        self.sent: list[tuple[str, dict | None]] = []
        self.closed = False
        self.healthy = True

    def send(self, method, params=None):
        self.sent.append((method, params))
        return {"result": {}}

    def js(self, expr):
        if "document.readyState" in expr:
            return "ready" if self.healthy else "loading"
        if "document.querySelector('textarea')" in expr:
            return self.healthy
        if "innerText" in expr:
            return ""
        return True

    def close(self):
        self.closed = True


class FakeProc:
    def __init__(self):
        self.terminated = False
        self.killed = False

    def poll(self):
        return 0 if (self.terminated or self.killed) else None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


class MemoryAndPoolTests(unittest.TestCase):
    def _make_cfg(self, tmpdir: str, **overrides) -> Config:
        base = dict(
            base_dir=tmpdir,
            profile_root=tmpdir,
            home_dir=tmpdir,
            chromium="chromium",
            cdp_port=19999,
            login_wait=2,
            viewport="1024,900",
            v8_max_old_space_mb=256,
            disk_cache_mb=16,
            block_static_assets=True,
            idle_shutdown_sec=300,
            warm_pool_size=2,
            warm_tab_ttl=180,
            chat_idle_stop_sec=0.35,
        )
        base.update(overrides)
        return Config(**base)

    def test_config_env_overrides(self):
        env = {
            "MUSE2API_VIEWPORT": "960,720",
            "MUSE2API_V8_MAX_OLD_SPACE_MB": "192",
            "MUSE2API_DISK_CACHE_MB": "8",
            "MUSE2API_BLOCK_STATIC_ASSETS": "0",
            "MUSE2API_IDLE_SHUTDOWN_SEC": "120",
            "MUSE2API_WARM_POOL_SIZE": "3",
            "MUSE2API_WARM_TAB_TTL": "90",
            "MUSE2API_CHAT_IDLE_STOP_SEC": "15",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Config()
        self.assertEqual(cfg.viewport, "960,720")
        self.assertEqual(cfg.v8_max_old_space_mb, 192)
        self.assertEqual(cfg.disk_cache_mb, 8)
        self.assertFalse(cfg.block_static_assets)
        self.assertEqual(cfg.idle_shutdown_sec, 120)
        self.assertEqual(cfg.warm_pool_size, 3)
        self.assertEqual(cfg.warm_tab_ttl, 90)
        self.assertEqual(cfg.chat_idle_stop_sec, 15.0)

    def test_chromium_args_hardening_and_fallback(self):
        with tempfile.TemporaryDirectory(prefix="muse-args-") as tmpdir:
            eng = MuseEngine(self._make_cfg(tmpdir, viewport="bad-value", disk_cache_mb=12, v8_max_old_space_mb=128))
            args = eng._chromium_args()
            self.assertIn("--window-size=1024,900", args)
            self.assertNotIn("--window-size=1440,2400", args)
            self.assertIn("--mute-audio", args)
            self.assertIn("--disable-extensions", args)
            self.assertIn("--disable-background-timer-throttling", args)
            self.assertIn(f"--disk-cache-size={12 * 1024 * 1024}", args)
            self.assertIn(f"--media-cache-size={12 * 1024 * 1024}", args)
            self.assertIn("--js-flags=--max-old-space-size=128", args)

            eng_nocap = MuseEngine(self._make_cfg(tmpdir, disk_cache_mb=0, v8_max_old_space_mb=0))
            args_nocap = eng_nocap._chromium_args()
            self.assertFalse(any(a.startswith("--disk-cache-size=") for a in args_nocap))
            self.assertFalse(any(a.startswith("--js-flags=") for a in args_nocap))

    def test_open_page_blocks_static_assets_and_tolerates_cdp_error(self):
        with tempfile.TemporaryDirectory(prefix="muse-block-") as tmpdir:
            eng = MuseEngine(self._make_cfg(tmpdir, block_static_assets=True))
            eng.browser = FakeBrowser()
            with patch.object(engine_mod, "CDP", FakePage):
                page = eng._open_page()
                methods = [m for m, _ in page.sent]
                self.assertIn("Network.setBlockedURLs", methods)
                eng.page = page
                eng.close_current_page()

            eng_off = MuseEngine(self._make_cfg(tmpdir, block_static_assets=False))
            eng_off.browser = FakeBrowser()
            with patch.object(engine_mod, "CDP", FakePage):
                page_off = eng_off._open_page()
                methods_off = [m for m, _ in page_off.sent]
                self.assertNotIn("Network.setBlockedURLs", methods_off)
                eng_off.page = page_off
                eng_off.close_current_page()

            class UnsupportedBlockPage(FakePage):
                def send(self, method, params=None):
                    if method == "Network.setBlockedURLs":
                        raise RuntimeError("unsupported")
                    return super().send(method, params)

            with patch.object(engine_mod, "CDP", UnsupportedBlockPage):
                page_u = eng._open_page()
                eng.page = page_u
                eng.close_current_page()

    def test_warm_pool_cross_thread_reuse_and_proxy_isolation(self):
        with tempfile.TemporaryDirectory(prefix="muse-warm-") as tmpdir:
            eng = MuseEngine(self._make_cfg(tmpdir, warm_pool_size=2, warm_tab_ttl=180))
            browser = FakeBrowser()
            eng.browser = browser
            proxies = {"acc-1": {"server": "http://127.0.0.1:8888"}}
            eng.proxy_resolver = lambda aid: proxies.get(aid)

            with patch.object(engine_mod, "CDP", FakePage), \
                 patch.object(engine_mod, "HTTPProxyRelay", FakeRelay), \
                 patch.object(eng, "renew_session_http", return_value={"cookies": {"hatch_sess": "ok"}}):

                first_page = {}

                def worker_first():
                    p = eng.ensure_page({"hatch_sess": "ok"}, account_id="acc-1")
                    first_page["page"] = p
                    first_page["ctx"] = eng.current_context_id
                    first_page["dl"] = eng.download_dir
                    eng.release_current_page(reusable=True)
                    self.assertIsNone(eng.page)
                    self.assertIsNone(eng.current_context_id)

                t1 = threading.Thread(target=worker_first)
                t1.start()
                t1.join()

                self.assertEqual(len(browser.created_contexts), 1)
                self.assertEqual(len(browser.disposed_contexts), 0)
                self.assertIn("acc-1", eng._warm_pool)
                self.assertTrue(os.path.isdir(first_page["dl"]))

                # Thread 2 reuses exact same warm page & context with zero new createBrowserContext!
                reused_page = {}

                def worker_second():
                    p = eng.ensure_page({"hatch_sess": "ok"}, account_id="acc-1")
                    reused_page["page"] = p
                    reused_page["ctx"] = eng.current_context_id
                    eng.release_current_page(reusable=True)

                t2 = threading.Thread(target=worker_second)
                t2.start()
                t2.join()

                self.assertIs(reused_page["page"], first_page["page"])
                self.assertEqual(reused_page["ctx"], first_page["ctx"])
                self.assertEqual(len(browser.created_contexts), 1)
                self.assertEqual(len(browser.disposed_contexts), 0)

                # Proxy change invalidates warm context and opens a fresh isolated one
                proxies["acc-1"] = {"server": "http://127.0.0.1:7777"}

                def worker_proxy_changed():
                    p = eng.ensure_page({"hatch_sess": "ok"}, account_id="acc-1")
                    self.assertIsNot(p, first_page["page"])
                    eng.release_current_page(reusable=False)

                t3 = threading.Thread(target=worker_proxy_changed)
                t3.start()
                t3.join()

                self.assertEqual(len(browser.created_contexts), 2)
                self.assertEqual(len(browser.disposed_contexts), 2)
                self.assertFalse(os.path.exists(first_page["dl"]))
                self.assertEqual(len(eng._warm_pool), 0)

    def test_warm_pool_lru_eviction_ttl_and_account_evict(self):
        with tempfile.TemporaryDirectory(prefix="muse-lru-") as tmpdir:
            eng = MuseEngine(self._make_cfg(tmpdir, warm_pool_size=2, warm_tab_ttl=60))
            browser = FakeBrowser()
            eng.browser = browser

            with patch.object(engine_mod, "CDP", FakePage), \
                 patch.object(eng, "renew_session_http", return_value={"cookies": {"hatch_sess": "ok"}}):
                for aid in ("a1", "a2", "a3"):
                    eng.ensure_page({"hatch_sess": "ok"}, account_id=aid)
                    eng.release_current_page(reusable=True)

                # Capacity=2 -> a1 evicted (ctx-1 disposed), a2 and a3 remain
                self.assertEqual(list(eng._warm_pool.keys()), ["a2", "a3"])
                self.assertEqual(browser.disposed_contexts, ["ctx-1"])

                # Manual eviction of a2
                self.assertTrue(eng.evict_account("a2"))
                self.assertFalse(eng.evict_account("a2"))
                self.assertEqual(browser.disposed_contexts, ["ctx-1", "ctx-2"])

                # TTL expiration of a3
                future = engine_mod._monotonic() + 120
                expired_count = eng.reap_expired_warm_pages(now=future)
                self.assertEqual(expired_count, 1)
                self.assertEqual(browser.disposed_contexts, ["ctx-1", "ctx-2", "ctx-3"])
                self.assertEqual(len(eng._active_contexts), 0)
                self.assertEqual(len(eng._download_dirs), 0)

    def test_idle_shutdown_respects_active_leases(self):
        with tempfile.TemporaryDirectory(prefix="muse-idle-") as tmpdir:
            eng = MuseEngine(self._make_cfg(tmpdir, idle_shutdown_sec=60, warm_tab_ttl=60))
            browser = FakeBrowser()
            eng.browser = browser
            eng.proc = FakeProc()

            with patch.object(engine_mod, "CDP", FakePage), \
                 patch.object(eng, "renew_session_http", return_value={"cookies": {"hatch_sess": "ok"}}):
                eng.ensure_page({"hatch_sess": "ok"}, account_id="a1")
                # Currently leased: must NOT shut down even far in the future
                self.assertFalse(eng.maybe_stop_if_idle(now=engine_mod._monotonic() + 999))
                self.assertIsNotNone(eng.browser)

                eng.release_current_page(reusable=True)
                # Not yet past idle_shutdown_sec
                self.assertFalse(eng.maybe_stop_if_idle(now=eng._last_activity_at + 10))
                self.assertIsNotNone(eng.browser)

                # Past idle_shutdown_sec: shuts down and cleans warm pool & proc
                self.assertTrue(eng.maybe_stop_if_idle(now=eng._last_activity_at + 65))
                self.assertIsNone(eng.browser)
                self.assertIsNone(eng.proc)
                self.assertTrue(browser.closed)
                self.assertEqual(len(eng._warm_pool), 0)
                self.assertEqual(len(eng._active_contexts), 0)

    def test_chat_stream_adaptive_polling(self):
        with tempfile.TemporaryDirectory(prefix="muse-stream-") as tmpdir:
            eng = MuseEngine(self._make_cfg(tmpdir, chat_idle_stop_sec=0.35))
            polls = iter([
                (0, "", True),
                (1, "Hello", True),
                (1, "Hello world", True),
                (1, "Hello world", False),
                (1, "Hello world", False),
                (1, "Hello world", False),
                (1, "Hello world", False),
            ])

            def fake_poll():
                try:
                    return next(polls)
                except StopIteration:
                    return (1, "Hello world", False)

            with patch.object(eng, "ensure_page"), \
                 patch.object(eng, "reset_thread"), \
                 patch.object(eng, "_send"), \
                 patch.object(eng, "_poll_chat", side_effect=fake_poll):
                chunks = list(eng.chat_stream({"hatch_sess": "ok"}, "hi", timeout=5, account_id="a1"))
            self.assertEqual("".join(chunks), "Hello world")

    def test_app_release_and_eviction_wiring(self):
        with tempfile.TemporaryDirectory(prefix="muse-app-wire-") as tmpdir:
            import app
            from store import Store
            temp_cfg = self._make_cfg(tmpdir)
            temp_cfg.ensure_dirs()
            temp_store = Store(temp_cfg)
            acc = temp_store.add_account({"hatch_sess": "cookie-1"}, label="wire-test")
            aid = acc["id"]
            release_calls: list[bool] = []
            evict_calls: list[str] = []
            with patch.object(app, "store", temp_store), \
                 patch.object(app.ACCOUNT_POOL, "store", temp_store), \
                 patch.object(app.engine, "start"), \
                 patch.object(app.engine, "renew_session_http", return_value={"cookies": {"hatch_sess": "cookie-1"}}), \
                 patch.object(app.engine, "chat_stream", return_value=iter(["ok"])), \
                 patch.object(app.engine, "release_current_page", side_effect=lambda reusable=True: release_calls.append(reusable)), \
                 patch.object(app.engine, "evict_account", side_effect=lambda x: evict_calls.append(x) or True):
                out = list(app.safe_chat_stream(acc["cookies"], "hi", None, 5, aid))
                self.assertEqual(out, ["ok"])
                self.assertEqual(release_calls, [True])

                app.update_cookies(aid, {"cookies": {"hatch_sess": "cookie-2"}})
                app.del_account(aid)
                self.assertEqual(evict_calls, [aid, aid])

    def test_onetap_renewal_evicts_warm_pool(self):
        with tempfile.TemporaryDirectory(prefix="muse-onetap-evict-") as tmpdir:
            import app
            from store import Store
            temp_cfg = self._make_cfg(tmpdir)
            temp_cfg.ensure_dirs()
            temp_store = Store(temp_cfg)
            acc = temp_store.add_account({"hatch_sess": "old-sess"}, label="ot-evict")
            aid = acc["id"]
            evict_calls: list[str] = []

            with patch.object(app, "store", temp_store), \
                 patch.object(app.engine, "evict_account", side_effect=lambda x: evict_calls.append(x) or True):
                with patch.object(app.engine, "renew_session_http", return_value={
                    "ok": True,
                    "one_tap_renewed": False,
                    "cookies": {"hatch_sess": "old-sess"},
                    "cookies_exp": {},
                    "vm_state": "RUNNING",
                }):
                    app._renew_and_persist(aid, wake_vm=False, force=True)
                self.assertEqual(evict_calls, [])

                with patch.object(app.engine, "renew_session_http", return_value={
                    "ok": True,
                    "one_tap_renewed": True,
                    "cookies": {"hatch_sess": "new-sess"},
                    "cookies_exp": {},
                    "vm_state": "RUNNING",
                }):
                    app._renew_and_persist(aid, wake_vm=False, force=True)
                self.assertEqual(evict_calls, [aid])


if __name__ == "__main__":
    unittest.main(verbosity=2)
