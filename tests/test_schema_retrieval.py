import unittest

from runtime.schema_retrieval import SchemaIndex


def table(name, *columns, keys=(), foreign_keys=()):
    return {
        "name": name,
        "description": "",
        "columns": [
            {"name": field, "description": description, "data_type": "TEXT", "nullable": True}
            for field, description in columns
        ],
        "primary_key": keys,
        "foreign_keys": foreign_keys,
    }


class SchemaRetrievalTests(unittest.TestCase):
    def test_one_table_uses_column_descriptions_and_keeps_complete_lines(self):
        index = SchemaIndex({"tables": [table("sheet", ("col0", "备注"), ("col1", "销售地区"))]})
        budget = len('TABLE "sheet"\n  "col1" TEXT')
        result = index.retrieve("按销售地区统计", count_tokens=len, max_tokens=budget)
        self.assertEqual(result.columns_by_table, {"sheet": ("col1",)})
        self.assertEqual(result.text, 'TABLE "sheet"\n  "col1" TEXT')
        self.assertEqual(result.token_count, budget)

    def test_join_path_keeps_both_fields_of_a_composite_key(self):
        index = SchemaIndex({"tables": [
            table("inventory", ("item_id", ""), ("warehouse_id", ""), ("stock", "库存"),
                  keys=("item_id", "warehouse_id")),
            table("supplier", ("supplier_id", ""), ("name", "供应商")),
            table("delivery", ("delivery_id", ""), ("item_id", ""), ("warehouse_id", ""),
                  ("supplier_id", ""), foreign_keys=(
                      {"columns": ["item_id", "warehouse_id"], "referenced_table": "Inventory",
                       "referenced_columns": ["ITEM_ID", "warehouse_id"]},
                      {"columns": ["supplier_id"], "referenced_table": "supplier",
                       "referenced_columns": ["supplier_id"]},
                  )),
        ]})
        result = index.retrieve("库存和供应商", count_tokens=len)
        self.assertEqual(set(result.columns_by_table), {"inventory", "supplier", "delivery"})
        self.assertIn('FK ("item_id", "warehouse_id") -> "inventory" ("item_id", "warehouse_id")', result.text)
        self.assertIn('FK ("supplier_id") -> "supplier" ("supplier_id")', result.text)

    def test_budget_smaller_than_one_table_returns_empty(self):
        index = SchemaIndex({"tables": [table("items", ("name", ""))]})
        result = index.retrieve("item name", count_tokens=len, max_tokens=1)
        self.assertEqual((result.text, result.token_count, result.columns_by_table), ("", 0, {}))
