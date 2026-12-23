"""Tests for MallFixtureServer multi-quantity stepper UI and /api/pay settlement."""

from __future__ import annotations

import asyncio
import json
import unittest
from urllib.request import Request, urlopen

from playwright.async_api import async_playwright

from deepdive.duplex.browser_node import DuplexBrowserNode, _local_roi_diff
from deepdive.duplex.protocol import CommandMessage
from deepdive.mall_app import CATALOG, MallFixtureServer


class TestMallFixtureApp(unittest.TestCase):
    def test_api_pay_multi_qty_calculation(self) -> None:
        mall = MallFixtureServer().start()
        try:
            p1, p2 = CATALOG[0], CATALOG[1]
            payload = json.dumps(
                {
                    "seed": "unit-1",
                    "items": [
                        {"id": p1["id"], "name": p1["name"], "price": p1["price"], "qty": 3},
                        {"id": p2["id"], "name": p2["name"], "price": p2["price"], "qty": 2},
                        {"id": "ignored", "name": "ZeroQty", "price": 999, "qty": 0},
                    ],
                }
            ).encode("utf-8")
            req = Request(
                f"{mall.base_url}/api/pay",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                order = json.loads(resp.read().decode("utf-8"))

            expected_total = p1["price"] * 3 + p2["price"] * 2
            self.assertEqual(order["total"], expected_total)
            self.assertEqual(len(order["items"]), 2)
            self.assertEqual(order["items"][0]["qty"], 3)
            self.assertEqual(order["items"][0]["subtotal"], p1["price"] * 3)
            self.assertEqual(order["items"][1]["qty"], 2)
            self.assertEqual(order["items"][1]["subtotal"], p2["price"] * 2)
        finally:
            mall.stop()

    def test_browser_buy_stepper_delete_and_checkout(self) -> None:
        async def _run() -> None:
            mall = MallFixtureServer().start()
            try:
                async with async_playwright() as pw:
                    try:
                        browser = await pw.chromium.launch(channel="chrome", headless=True)
                    except Exception:
                        browser = await pw.chromium.launch(headless=True)
                    page = await browser.new_page(viewport={"width": 1280, "height": 800})
                    await page.goto(f"{mall.base_url}/mall?seed=42", wait_until="domcontentloaded")
                    await page.wait_for_selector(".prod-card")

                    cards = page.locator(".prod-card")
                    c0 = cards.nth(0)
                    c1 = cards.nth(1)
                    sku0 = await c0.get_attribute("data-sku")
                    sku1 = await c1.get_attribute("data-sku")
                    p0 = next(x for x in CATALOG if x["id"] == sku0)
                    p1 = next(x for x in CATALOG if x["id"] == sku1)

                    # Initial state: '购买' button
                    self.assertEqual(await c0.locator(".buy-btn").text_content(), "购买")

                    # Click '购买' -> transforms into [- 1 +] stepper
                    await c0.locator(".buy-btn").click()
                    self.assertEqual(await c0.locator(".step-qty").text_content(), "1")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "1")

                    # Click '+' twice -> qty 3
                    await c0.locator(".step-plus").click()
                    await c0.locator(".step-plus").click()
                    self.assertEqual(await c0.locator(".step-qty").text_content(), "3")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "3")

                    # Click '-' once -> qty 2
                    await c0.locator(".step-minus").click()
                    self.assertEqual(await c0.locator(".step-qty").text_content(), "2")

                    # Add second product, then decrement from 1 -> 0 (deletes & restores '购买')
                    await c1.locator(".buy-btn").click()
                    self.assertEqual(await page.locator("#cart-count").text_content(), "3")
                    await c1.locator(".step-minus").click()
                    self.assertEqual(await c1.locator(".buy-btn").text_content(), "购买")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "2")

                    # Re-add second product to qty 4
                    await c1.locator(".buy-btn").click()
                    for _ in range(3):
                        await c1.locator(".step-plus").click()
                    self.assertEqual(await c1.locator(".step-qty").text_content(), "4")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "6")

                    # Open cart modal, adjust first product +1 -> 3 and verify underlying card syncs
                    await page.locator("#open-cart-btn").click()
                    cart_row0 = page.locator(f"#cart-items-list .cart-row[data-sku='{sku0}']")
                    await cart_row0.locator(".step-plus").click()
                    self.assertEqual(await cart_row0.locator(".step-qty").text_content(), "3")
                    self.assertEqual(await c0.locator(".step-qty").text_content(), "3")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "7")

                    # Add third product, delete it from inside cart modal (1 -> 0), verify card reverts to '购买'
                    c2 = cards.nth(2)
                    sku2 = await c2.get_attribute("data-sku")
                    await page.locator("#close-cart-btn").click()
                    await c2.locator(".buy-btn").click()
                    await page.locator("#open-cart-btn").click()
                    cart_row2 = page.locator(f"#cart-items-list .cart-row[data-sku='{sku2}']")
                    await cart_row2.locator(".step-minus").click()
                    self.assertEqual(await cart_row2.count(), 0)
                    self.assertEqual(await c2.locator(".buy-btn").text_content(), "购买")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "7")

                    # Checkout & pay
                    await page.locator("#checkout-btn").click()
                    await page.locator("#confirm-pay-btn").click()
                    await page.wait_for_selector("#success-modal:not(.hidden)")

                    self.assertEqual(len(mall.orders), 1)
                    order = mall.orders[0]
                    bought = {i["name"]: i["qty"] for i in order["items"]}
                    self.assertEqual(bought, {p0["name"]: 3, p1["name"]: 4})
                    self.assertEqual(order["total"], p0["price"] * 3 + p1["price"] * 4)

                    await browser.close()
            finally:
                mall.stop()

        asyncio.run(_run())

    def test_browser_node_back_guard_blocks_about_blank(self) -> None:
        async def _run() -> None:
            mall = MallFixtureServer().start()
            node = DuplexBrowserNode(headless=True)
            try:
                await node.start_browser(f"{mall.base_url}/mall?seed=77", record_video=False)
                # Initial entry right after about:blank must NOT go back
                self.assertFalse(await node._can_safely_go_back())
                with self.assertRaises(RuntimeError):
                    await node._run_atomic_op("back", {})
                self.assertIn("/mall?seed=77", node.page.url)

                # After navigating to a second page, back is allowed and returns to seed=77
                await node.page.goto(f"{mall.base_url}/mall?seed=88", wait_until="domcontentloaded")
                self.assertTrue(await node._can_safely_go_back())
                await node._run_atomic_op("back", {})
                self.assertIn("/mall?seed=77", node.page.url)
                self.assertFalse(await node._can_safely_go_back())
            finally:
                await node.close_browser(output_mp4=None)
                mall.stop()

        asyncio.run(_run())

    def test_cart_persists_across_page_reload_and_clears_after_pay(self) -> None:
        async def _run() -> None:
            mall = MallFixtureServer().start()
            try:
                async with async_playwright() as pw:
                    try:
                        browser = await pw.chromium.launch(channel="chrome", headless=True)
                    except Exception:
                        browser = await pw.chromium.launch(headless=True)
                    page = await browser.new_page(viewport={"width": 1280, "height": 800})
                    url = f"{mall.base_url}/mall?seed=101"
                    await page.goto(url, wait_until="domcontentloaded")
                    await page.wait_for_selector(".prod-card")

                    c0 = page.locator(".prod-card").nth(0)
                    sku0 = await c0.get_attribute("data-sku")
                    await c0.locator(".buy-btn").click()
                    await c0.locator(".step-plus").click()
                    self.assertEqual(await c0.locator(".step-qty").text_content(), "2")

                    # Reload same page -> cart must still retain qty 2
                    await page.goto(url, wait_until="domcontentloaded")
                    await page.wait_for_selector(".prod-card")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "2")
                    c0_reloaded = page.locator(f".prod-card[data-sku='{sku0}']")
                    self.assertEqual(await c0_reloaded.locator(".step-qty").text_content(), "2")

                    # Pay -> cart resets to 0
                    await page.locator("#open-cart-btn").click()
                    await page.locator("#checkout-btn").click()
                    await page.locator("#confirm-pay-btn").click()
                    await page.wait_for_selector("#success-modal:not(.hidden)")
                    self.assertEqual(await page.locator("#cart-count").text_content(), "0")
                    await browser.close()
            finally:
                mall.stop()

        asyncio.run(_run())

    def test_fail_fast_batch_aborts_repeated_dead_clicks_before_scroll(self) -> None:
        async def _run() -> None:
            mall = MallFixtureServer().start()
            node = DuplexBrowserNode(headless=True)
            sent_acks: list[dict] = []

            async def _capture_send(msg_json: str) -> None:
                data = json.loads(msg_json)
                if data.get("type") == "action_ack":
                    sent_acks.append(data)

            try:
                await node.start_browser(f"{mall.base_url}/mall?seed=55", record_video=False)
                node._ws_send = _capture_send  # type: ignore[method-assign]

                # Locate first card's '购买' button in normalized [0..1000] coordinates
                box = await node.page.locator(".prod-card").nth(0).locator(".buy-btn").bounding_box()
                assert box is not None
                nx1 = round((box["x"] / 1280.0) * 1000.0, 1)
                ny1 = round((box["y"] / 800.0) * 1000.0, 1)
                nx2 = round(((box["x"] + box["width"]) / 1280.0) * 1000.0, 1)
                ny2 = round(((box["y"] + box["height"]) / 800.0) * 1000.0, 1)
                buy_bbox = [nx1, ny1, nx2, ny2]

                # Simulate blind batch: 4 clicks on '购买' center + trailing scroll
                # Op #1 turns '购买' into [- 1 +]; ops #2 and #3 hit middle digit '1' (no effect) -> abort!
                cmd = CommandMessage(
                    cmd_id=1,
                    based_on_frame_id=1,
                    action="batch",
                    params={
                        "actions": [
                            {"action": "click", "params": {"bbox": buy_bbox}},
                            {"action": "click", "params": {"bbox": buy_bbox}},
                            {"action": "click", "params": {"bbox": buy_bbox}},
                            {"action": "click", "params": {"bbox": buy_bbox}},
                            {"action": "scroll", "params": {"delta_y": 500}},
                        ]
                    },
                    thought="blind batch test",
                )
                await node._execute_command(cmd)

                self.assertEqual(len(sent_acks), 1)
                ack = sent_acks[0]
                self.assertIn("batch_aborted", ack["error"])
                # Trailing scroll must NOT have run!
                self.assertEqual(ack["scroll_y_after"], 0.0)
                self.assertIsNotNone(ack["last_click_norm"])

                # Now verify clicking '+' once produces a non-zero local ROI diff
                plus_box = await node.page.locator(".prod-card").nth(0).locator(".step-plus").bounding_box()
                assert plus_box is not None
                pre = await node._screencast.capture_frame()  # type: ignore[union-attr]
                px = plus_box["x"] + plus_box["width"] / 2.0
                py = plus_box["y"] + plus_box["height"] / 2.0
                await node._raw_cdp_click(px, py)
                await asyncio.sleep(0.08)
                post = await node._screencast.capture_frame()  # type: ignore[union-attr]
                _, roi_px = _local_roi_diff(pre.image, post.image, px, py)
                self.assertGreaterEqual(roi_px, 12)
            finally:
                await node.close_browser(output_mp4=None)
                mall.stop()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
