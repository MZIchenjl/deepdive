"""Realistic 2-column infinite-scroll randomized E-Commerce SPA fixture."""

from __future__ import annotations

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# 20 distinct products with varied categories, prices, and clean visual colors
CATALOG: list[dict] = [
    {"id": "sku-01", "name": "AirPulse Pro 降噪耳机", "spec": "主动降噪 · 空间音频", "price": 1299, "tag": "数码", "color": "#2563eb", "icon": "🎧"},
    {"id": "sku-02", "name": "AeroBrew 手冲咖啡壶", "spec": "600ml 控温细口壶", "price": 349, "tag": "生活", "color": "#d97706", "icon": "☕"},
    {"id": "sku-03", "name": "TitanCup 钛金属保温杯", "spec": "500ml 超轻便携", "price": 269, "tag": "户外", "color": "#059669", "icon": "🥤"},
    {"id": "sku-04", "name": "KeyForge 75 机械键盘", "spec": "三模热插拔 · 静音轴", "price": 599, "tag": "数码", "color": "#7c3aed", "icon": "⌨️"},
    {"id": "sku-05", "name": "LumiDesk 护眼台灯", "spec": "国AA级 · 自动调光", "price": 299, "tag": "家居", "color": "#ca8a04", "icon": "💡"},
    {"id": "sku-06", "name": "Nordic 羊毛针织披肩", "spec": "100% 美利奴羊毛", "price": 459, "tag": "服饰", "color": "#be185d", "icon": "🧣"},
    {"id": "sku-07", "name": "SwiftCharge 140W 氮化镓", "spec": "3C1A 快充头", "price": 239, "tag": "数码", "color": "#0284c7", "icon": "🔌"},
    {"id": "sku-08", "name": "CloudStep 缓震跑鞋", "spec": "碳板轻量 · 42码", "price": 699, "tag": "运动", "color": "#dc2626", "icon": "👟"},
    {"id": "sku-09", "name": "ZenMat 天然橡胶瑜伽垫", "spec": "6mm 防滑加宽", "price": 189, "tag": "运动", "color": "#16a34a", "icon": "🧘"},
    {"id": "sku-10", "name": "PixelDock 雷电5 扩展坞", "spec": "12合1 · 8K输出", "price": 899, "tag": "数码", "color": "#4f46e5", "icon": "🖥️"},
    {"id": "sku-11", "name": "PureMist 超声波加湿器", "spec": "4L 静音无雾", "price": 329, "tag": "家居", "color": "#0891b2", "icon": "💧"},
    {"id": "sku-12", "name": "RoastLab 埃塞耶加雪菲", "spec": "中浅烘焙 454g 咖啡豆", "price": 128, "tag": "食品", "color": "#92400e", "icon": "🫘"},
    {"id": "sku-13", "name": "TrailPack 28L 城市双肩包", "spec": "防水尼龙 · 16寸电脑仓", "price": 529, "tag": "箱包", "color": "#334155", "icon": "🎒"},
    {"id": "sku-14", "name": "CrispAir 空气炸锅 5L", "spec": "可视玻璃窗 · 立体热风", "price": 399, "tag": "厨电", "color": "#ea580c", "icon": "🍳"},
    {"id": "sku-15", "name": "SoundBar Mini 桌面音箱", "spec": "蓝牙5.4 · 双低音振膜", "price": 449, "tag": "数码", "color": "#6d28d9", "icon": "🔊"},
    {"id": "sku-16", "name": "SilkSleep 桑蚕丝眼罩", "spec": "22姆米 · 遮光透气", "price": 119, "tag": "家居", "color": "#9333ea", "icon": "😴"},
    {"id": "sku-17", "name": "MiniVac 无线车载吸尘器", "spec": "18000Pa 大吸力", "price": 219, "tag": "生活", "color": "#0f766e", "icon": "🧹"},
    {"id": "sku-18", "name": "Matcha Uji 宇治抹茶粉", "spec": "丸久小山园 100g", "price": 158, "tag": "食品", "color": "#15803d", "icon": "🍵"},
    {"id": "sku-19", "name": "FlexStand 铝合金笔记本支架", "spec": "双轴升降 · 散热镂空", "price": 149, "tag": "数码", "color": "#475569", "icon": "💻"},
    {"id": "sku-20", "name": "GlowWatch 智能运动手表", "spec": "双频GPS · 14天续航", "price": 1099, "tag": "运动", "color": "#e11d48", "icon": "⌚"},
]

MALL_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>DeepDive 闪购商城 (2列动态加载)</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif;
    background: #f1f5f9; color: #0f172a;
  }
  .header {
    position: sticky; top: 0; z-index: 100;
    height: 62px; padding: 0 28px;
    background: #0f172a; color: #f8fafc;
    display: flex; align-items: center; justify-content: space-between;
    box-shadow: 0 4px 16px rgba(15,23,42,0.18);
  }
  .logo { font-size: 20px; font-weight: 800; color: #38bdf8; display: flex; align-items: center; gap: 10px; }
  .seed-tag { font-size: 12px; color: #94a3b8; background: #1e293b; padding: 4px 10px; border-radius: 999px; }
  .cart-btn {
    background: #2563eb; color: #fff; border: none; border-radius: 999px;
    padding: 9px 18px; font-size: 14px; font-weight: 700; cursor: pointer;
    display: flex; align-items: center; gap: 8px;
  }
  .cart-btn:hover { background: #1d4ed8; }
  .cart-badge {
    background: #ef4444; color: #fff; border-radius: 999px;
    min-width: 22px; height: 22px; padding: 0 6px;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 800;
  }
  .feed-wrap {
    max-width: 820px; margin: 20px auto 60px; padding: 0 18px;
  }
  .feed-meta {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px; font-size: 13px; color: #475569;
  }
  /* 2-column shopping app grid */
  .grid-2col {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  .prod-card {
    background: #fff; border-radius: 14px; overflow: hidden;
    border: 1px solid #e2e8f0; box-shadow: 0 2px 10px rgba(15,23,42,0.05);
    display: flex; flex-direction: column;
  }
  .prod-thumb {
    height: 118px; display: flex; align-items: center; justify-content: space-between;
    padding: 16px 20px; color: #fff; position: relative;
  }
  .prod-icon { font-size: 46px; filter: drop-shadow(0 4px 8px rgba(0,0,0,0.2)); }
  .prod-tag {
    background: rgba(255,255,255,0.22); backdrop-filter: blur(4px);
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }
  .prod-body { padding: 14px 16px 16px; display: flex; flex-direction: column; flex: 1; }
  .prod-title { font-size: 17px; font-weight: 800; color: #0f172a; margin-bottom: 4px; }
  .prod-spec { font-size: 13px; color: #64748b; margin-bottom: 14px; }
  .prod-footer {
    margin-top: auto; display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .prod-price { font-size: 20px; font-weight: 900; color: #e11d48; }
  .buy-btn {
    background: #0f172a; color: #fff; border: none; border-radius: 8px;
    min-width: 102px; height: 36px; padding: 0 16px;
    font-size: 14px; font-weight: 800; cursor: pointer; user-select: none;
  }
  .buy-btn:hover { background: #1e293b; }
  .stepper {
    display: inline-flex; align-items: center; height: 36px;
    border: 1.5px solid #059669; border-radius: 8px; overflow: hidden;
    background: #fff; user-select: none;
  }
  .step-btn {
    width: 34px; height: 100%; border: none;
    font-size: 18px; font-weight: 900; line-height: 1; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; user-select: none;
  }
  .step-minus { background: #f1f5f9; color: #0f172a; }
  .step-minus:hover { background: #e2e8f0; }
  .step-minus.is-delete { background: #fef2f2; color: #dc2626; }
  .step-minus.is-delete:hover { background: #fee2e2; }
  .step-qty {
    min-width: 34px; height: 100%; padding: 0 4px;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 15px; font-weight: 900; color: #059669; background: #ecfdf5;
  }
  .step-plus { background: #059669; color: #fff; }
  .step-plus:hover { background: #047857; }
  .loader-bar {
    margin: 22px 0; padding: 18px; border-radius: 12px; background: #fff;
    border: 1px dashed #94a3b8; text-align: center; color: #475569; font-size: 14px;
    display: flex; align-items: center; justify-content: center; gap: 12px;
  }
  .spinner {
    width: 20px; height: 20px; border: 3px solid #cbd5e1; border-top-color: #2563eb;
    border-radius: 50%; animation: spin 0.45s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .end-banner {
    margin: 22px 0; padding: 14px; text-align: center; color: #64748b;
    font-size: 13px; font-weight: 600; background: #e2e8f0; border-radius: 10px;
  }
  .hidden { display: none !important; }

  /* Toast */
  #toast {
    position: fixed; top: 76px; left: 50%; transform: translateX(-50%); z-index: 500;
    background: #059669; color: #fff; font-weight: 800; font-size: 14px;
    padding: 11px 22px; border-radius: 999px; box-shadow: 0 10px 25px rgba(5,150,105,0.4);
  }

  /* Cart Drawer & Checkout Modal */
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(15,23,42,0.55); z-index: 300;
    display: flex; align-items: center; justify-content: center;
  }
  .modal-card {
    width: 580px; max-height: 82vh; overflow-y: auto;
    background: #fff; border-radius: 16px; padding: 24px 26px;
    box-shadow: 0 24px 60px rgba(0,0,0,0.35);
  }
  .modal-head {
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 14px; border-bottom: 1px solid #e2e8f0; margin-bottom: 16px;
  }
  .modal-title { font-size: 20px; font-weight: 800; margin: 0; }
  .close-btn {
    background: #f1f5f9; border: none; border-radius: 8px; padding: 6px 12px;
    cursor: pointer; font-weight: 700; color: #334155;
  }
  .cart-row {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    padding: 12px 0; border-bottom: 1px solid #f1f5f9;
  }
  .cart-row-right {
    display: flex; align-items: center; gap: 14px; flex-shrink: 0;
  }
  .cart-row-subtotal {
    font-weight: 800; color: #e11d48; font-size: 16px; min-width: 74px; text-align: right;
  }
  .cart-summary {
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 18px; padding-top: 14px; border-top: 2px solid #e2e8f0;
  }
  .total-price { font-size: 24px; font-weight: 900; color: #e11d48; }
  .primary-cta {
    background: #2563eb; color: #fff; border: none; border-radius: 10px;
    padding: 12px 24px; font-size: 15px; font-weight: 800; cursor: pointer;
  }
  .primary-cta:disabled { opacity: 0.45; cursor: not-allowed; }
  .pay-cta {
    width: 100%; background: #059669; color: #fff; border: none; border-radius: 10px;
    padding: 14px 24px; font-size: 16px; font-weight: 800; cursor: pointer; margin-top: 16px;
  }
  .pay-method {
    display: flex; align-items: center; justify-content: space-between;
    padding: 13px 16px; border: 2px solid #cbd5e1; border-radius: 10px;
    margin-bottom: 10px; cursor: pointer; font-weight: 700;
  }
  .pay-method.selected { border-color: #059669; background: #ecfdf5; color: #065f46; }
  .success-box {
    text-align: center; padding: 12px 8px;
  }
  .success-icon { font-size: 52px; margin-bottom: 8px; }
  .order-items {
    text-align: left; background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 14px 16px; margin: 16px 0;
  }
</style>
</head>
<body>
  <div class="header">
    <div class="logo">
      <span>🛍️ DeepDive 闪购商城</span>
      <span class="seed-tag" id="seed-pill">随机排序中</span>
    </div>
    <button id="open-cart-btn" data-testid="open-cart-btn" class="cart-btn">
      <span>购物车</span>
      <span id="cart-count" class="cart-badge">0</span>
    </button>
  </div>

  <div id="toast" class="hidden"></div>

  <div class="feed-wrap">
    <div class="feed-meta">
      <span>猜你喜欢 · 2列瀑布流动态推荐</span>
      <span id="loaded-info">已加载 0 件商品</span>
    </div>
    <div id="product-grid" class="grid-2col"></div>
    <div id="scroll-loader" class="loader-bar hidden">
      <div class="spinner"></div>
      <span>正在加载更多推荐商品...</span>
    </div>
    <div id="end-banner" class="end-banner hidden">—— 已经到底啦，全部商品已加载完毕 ——</div>
    <div id="sentinel" style="height: 20px;"></div>
  </div>

  <!-- CART MODAL -->
  <div id="cart-modal" class="modal-backdrop hidden">
    <div class="modal-card">
      <div class="modal-head">
        <h3 class="modal-title">我的购物车</h3>
        <button id="close-cart-btn" class="close-btn">关闭</button>
      </div>
      <div id="cart-items-list"></div>
      <div class="cart-summary">
        <div>
          <div id="cart-total-label" style="font-size:13px; color:#64748b;">共 0 件 · 应付总额</div>
          <div class="total-price" id="cart-total">¥0</div>
        </div>
        <button id="checkout-btn" data-testid="checkout-btn" class="primary-cta">去结算</button>
      </div>
    </div>
  </div>

  <!-- PAYMENT MODAL -->
  <div id="pay-modal" class="modal-backdrop hidden">
    <div class="modal-card">
      <div class="modal-head">
        <h3 class="modal-title">确认订单并支付</h3>
        <button id="close-pay-btn" class="close-btn">返回</button>
      </div>
      <div id="pay-order-preview" class="order-items"></div>
      <div style="font-size:13px; color:#64748b; margin-bottom:8px; font-weight:700;">选择支付方式</div>
      <div class="pay-method selected" data-method="apple_pay">
        <span>Apple Pay 极速支付</span><span>已选中 ✓</span>
      </div>
      <div class="pay-method" data-method="wechat_pay">
        <span>微信支付</span><span></span>
      </div>
      <div id="pay-loading" class="loader-bar hidden">
        <div class="spinner"></div>
        <span>正在安全扣款并生成订单...</span>
      </div>
      <button id="confirm-pay-btn" data-testid="confirm-pay-btn" class="pay-cta">
        立即支付 <span id="pay-btn-amount">¥0</span>
      </button>
    </div>
  </div>

  <!-- ORDER SUCCESS MODAL -->
  <div id="success-modal" class="modal-backdrop hidden">
    <div class="modal-card">
      <div class="success-box">
        <div class="success-icon">✅</div>
        <h2 style="margin:0 0 6px; color:#059669;">支付成功</h2>
        <div id="success-order-id" style="font-size:14px; color:#64748b; font-weight:700;"></div>
        <div id="success-items-box" class="order-items"></div>
        <div style="font-size:18px; font-weight:900; color:#0f172a;">实付金额：<span id="success-total" style="color:#e11d48;"></span></div>
      </div>
    </div>
  </div>

<script>
  const params = new URLSearchParams(window.location.search);
  const seed = params.get('seed') || String(Math.floor(Math.random() * 100000));
  document.getElementById('seed-pill').textContent = `Seed #${seed}`;

  const CART_STORAGE_KEY = `deepdive_mall_cart_${seed}`;
  let page = 1;
  let hasMore = true;
  let loading = false;
  let totalLoaded = 0;
  const cart = new Map(); // id -> { ...product, qty }
  const cardActionSlots = new Map(); // id -> HTMLElement

  function saveCartToSession() {
    try {
      const serialized = Array.from(cart.values()).map(i => ({
        id: i.id, name: i.name, spec: i.spec, price: i.price,
        tag: i.tag, color: i.color, icon: i.icon, qty: i.qty,
      }));
      window.sessionStorage.setItem(CART_STORAGE_KEY, JSON.stringify(serialized));
    } catch (_) {}
  }

  function loadCartFromSession() {
    try {
      const raw = window.sessionStorage.getItem(CART_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return;
      for (const item of parsed) {
        const q = Math.max(0, Number(item.qty || 0));
        if (item && item.id && q > 0) {
          cart.set(item.id, { ...item, qty: q });
        }
      }
    } catch (_) {}
  }

  let toastTimer = null;
  function showToast(msg, ms = 750) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.classList.remove('hidden');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), ms);
  }

  function getQty(skuId) {
    const entry = cart.get(skuId);
    return entry ? entry.qty : 0;
  }

  function totalCartCount() {
    let n = 0;
    for (const item of cart.values()) n += item.qty;
    return n;
  }

  function buildStepper(product, qty) {
    const wrap = document.createElement('div');
    wrap.className = 'stepper';
    wrap.dataset.sku = product.id;

    const minusBtn = document.createElement('button');
    minusBtn.type = 'button';
    minusBtn.className = qty <= 1 ? 'step-btn step-minus is-delete' : 'step-btn step-minus';
    minusBtn.textContent = '-';
    minusBtn.title = qty <= 1 ? '删除商品' : '减少数量';
    minusBtn.setAttribute('aria-label', qty <= 1 ? `删除 ${product.name}` : `减少 ${product.name}`);
    minusBtn.addEventListener('click', () => setQty(product, getQty(product.id) - 1));

    const qtySpan = document.createElement('span');
    qtySpan.className = 'step-qty';
    qtySpan.textContent = String(qty);

    const plusBtn = document.createElement('button');
    plusBtn.type = 'button';
    plusBtn.className = 'step-btn step-plus';
    plusBtn.textContent = '+';
    plusBtn.title = '增加数量';
    plusBtn.setAttribute('aria-label', `增加 ${product.name}`);
    plusBtn.addEventListener('click', () => setQty(product, getQty(product.id) + 1));

    wrap.appendChild(minusBtn);
    wrap.appendChild(qtySpan);
    wrap.appendChild(plusBtn);
    return wrap;
  }

  function renderCardAction(product) {
    const slot = cardActionSlots.get(product.id);
    if (!slot) return;
    slot.innerHTML = '';
    const qty = getQty(product.id);
    if (qty <= 0) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'buy-btn';
      btn.textContent = '购买';
      btn.addEventListener('click', () => setQty(product, 1));
      slot.appendChild(btn);
    } else {
      slot.appendChild(buildStepper(product, qty));
    }
  }

  function setQty(product, nextQty) {
    const prevQty = getQty(product.id);
    const clamped = Math.max(0, nextQty);
    if (clamped === 0) {
      cart.delete(product.id);
    } else {
      cart.set(product.id, { ...product, qty: clamped });
    }
    saveCartToSession();
    renderCardAction(product);
    updateCartUI();
    if (prevQty === 0 && clamped > 0) {
      showToast(`已购买：${product.name} ×${clamped}`, 700);
    } else if (clamped === 0 && prevQty > 0) {
      showToast(`已删除：${product.name}`, 700);
    } else if (clamped > prevQty) {
      showToast(`${product.name} ×${clamped}`, 650);
    } else if (clamped < prevQty) {
      showToast(`${product.name} ×${clamped}`, 650);
    }
  }

  function updateCartUI() {
    const count = totalCartCount();
    document.getElementById('cart-count').textContent = String(count);
    const listEl = document.getElementById('cart-items-list');
    let total = 0;
    if (cart.size === 0) {
      listEl.innerHTML = '<div style="padding:24px; text-align:center; color:#94a3b8;">购物车还是空的</div>';
    } else {
      listEl.innerHTML = '';
      for (const item of cart.values()) {
        const sub = item.price * item.qty;
        total += sub;
        const row = document.createElement('div');
        row.className = 'cart-row';
        row.dataset.sku = item.id;

        const info = document.createElement('div');
        info.innerHTML = `
          <div style="font-weight:800; font-size:15px;">${item.icon} ${item.name}</div>
          <div style="font-size:12px; color:#64748b;">${item.spec} · 单价 ¥${item.price}</div>
        `;

        const right = document.createElement('div');
        right.className = 'cart-row-right';
        right.appendChild(buildStepper(item, item.qty));

        const subEl = document.createElement('div');
        subEl.className = 'cart-row-subtotal';
        subEl.textContent = `¥${sub}`;
        right.appendChild(subEl);

        row.appendChild(info);
        row.appendChild(right);
        listEl.appendChild(row);
      }
    }
    document.getElementById('cart-total-label').textContent = `共 ${count} 件 · 应付总额`;
    document.getElementById('cart-total').textContent = `¥${total}`;
    document.getElementById('pay-btn-amount').textContent = `¥${total}`;
    document.getElementById('checkout-btn').disabled = cart.size === 0;
  }

  function renderProducts(items) {
    const grid = document.getElementById('product-grid');
    for (const p of items) {
      const card = document.createElement('div');
      card.className = 'prod-card';
      card.dataset.sku = p.id;
      card.innerHTML = `
        <div class="prod-thumb" style="background: linear-gradient(135deg, ${p.color}, #0f172a);">
          <div class="prod-icon">${p.icon}</div>
          <div class="prod-tag">${p.tag}</div>
        </div>
        <div class="prod-body">
          <div class="prod-title">${p.name}</div>
          <div class="prod-spec">${p.spec}</div>
          <div class="prod-footer">
            <div class="prod-price">¥${p.price}</div>
            <div class="prod-action"></div>
          </div>
        </div>
      `;
      const actionSlot = card.querySelector('.prod-action');
      cardActionSlots.set(p.id, actionSlot);
      renderCardAction(p);
      grid.appendChild(card);
    }
    totalLoaded += items.length;
    document.getElementById('loaded-info').textContent = `已加载 ${totalLoaded} 件商品`;
  }

  async function loadNextPage() {
    if (loading || !hasMore) return;
    loading = true;
    document.getElementById('scroll-loader').classList.remove('hidden');
    const res = await fetch(`/api/products?seed=${encodeURIComponent(seed)}&page=${page}&size=6`);
    const data = await res.json();
    document.getElementById('scroll-loader').classList.add('hidden');
    renderProducts(data.items);
    hasMore = data.has_more;
    page += 1;
    loading = false;
    if (!hasMore) {
      document.getElementById('end-banner').classList.remove('hidden');
    }
  }

  // Trigger dynamic loading whenever user scrolls near bottom (real shopping app behavior)
  function checkScrollLoad() {
    const scrollBottom = window.scrollY + window.innerHeight;
    const docHeight = document.documentElement.scrollHeight;
    if (docHeight - scrollBottom < 260) {
      loadNextPage();
    }
  }
  window.addEventListener('scroll', checkScrollLoad, { passive: true });

  // Modals
  document.getElementById('open-cart-btn').addEventListener('click', () => {
    updateCartUI();
    document.getElementById('cart-modal').classList.remove('hidden');
  });
  document.getElementById('close-cart-btn').addEventListener('click', () => {
    document.getElementById('cart-modal').classList.add('hidden');
  });
  document.getElementById('checkout-btn').addEventListener('click', () => {
    if (cart.size === 0) return;
    document.getElementById('cart-modal').classList.add('hidden');
    const preview = document.getElementById('pay-order-preview');
    preview.innerHTML = Array.from(cart.values())
      .map(i => `<div style="display:flex;justify-content:space-between;padding:4px 0;"><span>${i.name} × ${i.qty}</span><strong>¥${i.price * i.qty}</strong></div>`)
      .join('');
    document.getElementById('pay-modal').classList.remove('hidden');
  });
  document.getElementById('close-pay-btn').addEventListener('click', () => {
    document.getElementById('pay-modal').classList.add('hidden');
  });

  document.getElementById('confirm-pay-btn').addEventListener('click', async () => {
    if (cart.size === 0) return;
    document.getElementById('pay-loading').classList.remove('hidden');
    const items = Array.from(cart.values());
    const res = await fetch('/api/pay', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        seed,
        items: items.map(i => ({ id: i.id, name: i.name, price: i.price, qty: i.qty })),
      }),
    });
    const order = await res.json();
    document.getElementById('pay-loading').classList.add('hidden');
    document.getElementById('pay-modal').classList.add('hidden');

    document.getElementById('success-order-id').textContent = `订单号：${order.order_id}`;
    document.getElementById('success-items-box').innerHTML = order.items
      .map(i => `<div style="display:flex;justify-content:space-between;padding:5px 0;"><span>${i.name} × ${i.qty}</span><strong>¥${i.subtotal}</strong></div>`)
      .join('');
    document.getElementById('success-total').textContent = `¥${order.total}`;
    document.getElementById('success-modal').classList.remove('hidden');
    const paidItems = Array.from(cart.values());
    cart.clear();
    saveCartToSession();
    for (const p of paidItems) renderCardAction(p);
    updateCartUI();
    showToast(`支付成功！订单 ${order.order_id}`, 850);
  });

  // Restore any in-tab session cart (survives page refresh like a real shopping app)
  loadCartFromSession();
  updateCartUI();
  // Initial batch (only first 6 items; remaining 14 require dynamic scroll loading!)
  loadNextPage();
</script>
</body>
</html>
"""


class MallFixtureServer:
    """In-process localhost 2-column infinite-scroll randomized Mall backend."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._shuffled_by_seed: dict[str, list[dict]] = {}
        self.orders: list[dict] = []
        self._order_seq = 8801

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://{self.host}:{self._server.server_address[1]}"

    def get_catalog_for_seed(self, seed: str) -> list[dict]:
        if seed not in self._shuffled_by_seed:
            items = list(CATALOG)
            rng = random.Random(seed)
            rng.shuffle(items)
            self._shuffled_by_seed[seed] = items
        return self._shuffled_by_seed[seed]

    def get_positions_for_seed(self, seed: str, target_names: list[str]) -> dict[str, int]:
        """Ground-truth 1-based index of each target item in the shuffled feed (for test logging)."""
        cat = self.get_catalog_for_seed(seed)
        pos: dict[str, int] = {}
        for idx, item in enumerate(cat, start=1):
            if item["name"] in target_names:
                pos[item["name"]] = idx
        return pos

    def start(self) -> "MallFixtureServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path in ("/", "/mall"):
                    body = MALL_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if parsed.path == "/api/products":
                    qs = parse_qs(parsed.query)
                    seed = qs.get("seed", ["default"])[0]
                    page = max(1, int(qs.get("page", ["1"])[0]))
                    size = max(1, int(qs.get("size", ["6"])[0]))
                    # Simulate real network latency for dynamic lazy pagination
                    time.sleep(0.22 if page > 1 else 0.12)
                    full = outer.get_catalog_for_seed(seed)
                    start_i = (page - 1) * size
                    batch = full[start_i : start_i + size]
                    payload = json.dumps(
                        {
                            "seed": seed,
                            "page": page,
                            "items": batch,
                            "has_more": (start_i + size) < len(full),
                            "total": len(full),
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                if self.path == "/api/pay":
                    time.sleep(0.30)
                    body = json.loads(raw.decode("utf-8"))
                    raw_items = body.get("items", [])
                    items = []
                    for i in raw_items:
                        qty = max(0, int(i.get("qty", 1)))
                        if qty <= 0:
                            continue
                        price = int(i.get("price", 0))
                        items.append(
                            {
                                "id": i.get("id", ""),
                                "name": i.get("name", ""),
                                "price": price,
                                "qty": qty,
                                "subtotal": price * qty,
                            }
                        )
                    total = sum(int(i["subtotal"]) for i in items)
                    order = {
                        "order_id": f"ORD-{outer._order_seq}",
                        "seed": body.get("seed", ""),
                        "items": items,
                        "total": total,
                        "status": "PAID",
                    }
                    outer._order_seq += 1
                    outer.orders.append(order)
                    payload = json.dumps(order, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                self.send_response(404)
                self.end_headers()

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
