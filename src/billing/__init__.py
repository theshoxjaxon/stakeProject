"""Subscriptions and plan entitlements: framework-free core, used by the API layer.

plans.py        effective_plan / grant_subscription — the rules (no HTTP, no Redis)
entitlements.py what a plan includes (reads config.ENTITLEMENTS)
catalog.py      prices and how to display them
orders.py       order creation (the amount is copied from the price)
referrals.py    invite a friend: a free week for both when the friend first pays
service.py      grant_and_commit: the transaction + plan-cache invalidation
"""
