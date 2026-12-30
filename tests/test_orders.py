"""Order-integrity tests: the server, not the model or browser, sets prices.

Run from orderbot-backend/:  python -m unittest discover tests
Needs only the standard library: app/orders.py has no DB or network imports.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.orders import (  # noqa: E402
    MAX_QTY_PER_LINE, OrderValidationError, build_order, classify_nigerian_phone,
    extract_order_block, price_items,
)

MENU = [
    {"id": 1, "name": "Beef Suya", "price": 2500, "category": "Suya", "available": True},
    {"id": 2, "name": "Chicken Suya", "price": 2000, "category": "Suya", "available": True},
    {"id": 3, "name": "Coke", "price": 500, "category": "Drinks", "available": True},
    {"id": 4, "name": "Ram Suya", "price": 3000, "category": "Suya", "available": False},
]


def payload(**overrides):
    base = {
        "customer_name": "Ade",
        "customer_phone": "08012345678",
        "items": [{"name": "Beef Suya", "price": 2500, "quantity": 2, "packaging_note": ""}],
        "total_price": 5000,
        "notes": "",
    }
    base.update(overrides)
    return base


class PriceTampering(unittest.TestCase):
    def test_client_prices_and_total_are_ignored(self):
        order = build_order(payload(
            items=[{"name": "Beef Suya", "price": 1, "quantity": 50}],
            total_price=1,
        ), MENU)
        self.assertEqual(order["items"][0]["price"], 2500)
        self.assertEqual(order["total_price"], 2500 * 50)

    def test_model_arithmetic_error_is_corrected(self):
        order = build_order(payload(
            items=[{"name": "Beef Suya", "quantity": 2}, {"name": "Coke", "quantity": 3}],
            total_price=6000,  # wrong: real total is 6500
        ), MENU)
        self.assertEqual(order["total_price"], 6500)

    def test_negative_and_zero_quantities_rejected(self):
        for qty in (0, -3, True, 2.5, "two", MAX_QTY_PER_LINE + 1):
            with self.subTest(qty=qty), self.assertRaises(OrderValidationError):
                build_order(payload(items=[{"name": "Coke", "quantity": qty}]), MENU)


class MenuMatching(unittest.TestCase):
    def test_invented_item_rejected_and_named(self):
        with self.assertRaises(OrderValidationError) as ctx:
            build_order(payload(items=[{"name": "Lobster Thermidor", "quantity": 1}]), MENU)
        self.assertIn("Lobster Thermidor", str(ctx.exception))

    def test_unavailable_item_rejected(self):
        with self.assertRaises(OrderValidationError):
            price_items([{"name": "Ram Suya", "quantity": 1}], MENU)

    def test_name_match_is_case_and_space_insensitive_and_canonicalised(self):
        lines, _ = price_items([{"name": "  beef   SUYA ", "quantity": 1}], MENU)
        self.assertEqual(lines[0]["name"], "Beef Suya")
        self.assertEqual(lines[0]["menu_item_id"], 1)

    def test_cart_can_match_by_id(self):
        lines, total = price_items([{"id": 3, "name": "renamed", "quantity": 4}], MENU)
        self.assertEqual((lines[0]["name"], total), ("Coke", 2000))

    def test_packaged_entries_each_priced(self):
        items = [{"name": "Chicken Suya", "quantity": 1, "packaging_note": f"Package {i}"} for i in range(1, 4)]
        lines, total = price_items(items, MENU)
        self.assertEqual(len(lines), 3)
        self.assertEqual(total, 6000)
        self.assertEqual(lines[2]["packaging_note"], "Package 3")

    def test_empty_order_rejected(self):
        for items in ([], None, "Beef Suya"):
            with self.subTest(items=items), self.assertRaises(OrderValidationError):
                price_items(items, MENU)


class CustomerFields(unittest.TestCase):
    def test_blank_name_rejected(self):
        with self.assertRaises(OrderValidationError):
            build_order(payload(customer_name="   "), MENU)

    def test_phone_normalised_to_local(self):
        self.assertEqual(build_order(payload(customer_phone="+234 801 234 5678"), MENU)["customer_phone"], "08012345678")

    def test_invalid_phone_rejected(self):
        with self.assertRaises(OrderValidationError):
            build_order(payload(customer_phone="12345"), MENU)

    def test_chat_and_orders_agree_on_landlines(self):
        # Chat used to accept landlines that /orders then rejected (<11 digits).
        kind, _ = classify_nigerian_phone("01234567")
        self.assertEqual(kind, "landline")
        self.assertEqual(build_order(payload(customer_phone="01234567"), MENU)["customer_phone"], "01234567")


class BlockParsing(unittest.TestCase):
    def test_no_block(self):
        self.assertIsNone(extract_order_block("What would you like?"))

    def test_block_parsed_from_reply(self):
        text = 'Done!\n[ORDER_CONFIRMED]{"customer_name":"Ade","items":[]}[/ORDER_CONFIRMED]'
        self.assertEqual(extract_order_block(text)["customer_name"], "Ade")

    def test_malformed_block_raises(self):
        with self.assertRaises(OrderValidationError):
            extract_order_block('[ORDER_CONFIRMED]{"customer_name": "Ade",,}[/ORDER_CONFIRMED]')


if __name__ == "__main__":
    unittest.main()
