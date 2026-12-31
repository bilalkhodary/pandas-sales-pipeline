import os
import pandas as pd


# =============================================================================
# SECTION 01: SOURCE DATA INITIALIZATION
# =============================================================================

customers = pd.DataFrame({
    "CustomerID": [101, 102, 103, 104, 105, 106],
    "CustomerName": ["Ahmed", "Sara", "Omar", "Mona", "Nour", "Ali"],
    "City": ["Cairo", "Giza", "Cairo", "Alexandria", "Giza", "Cairo"],
})

products = pd.DataFrame({
    "ProductID": [1, 2, 3, 4, 5],
    "ProductName": ["Laptop", "Mouse", "Keyboard", "Monitor", "Headphones"],
    "Category": ["Electronics", "Accessories", "Accessories", "Electronics", "Accessories"],
    "UnitPrice": [25000, 500, 1200, 7000, 1800],
})

orders = pd.DataFrame({
    "OrderID": [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1002],
    "CustomerID": [101, 102, 101, 103, 104, 102, 105, 999, 103, 104, 102],
    "ProductID": [1, 2, 3, 4, 2, 5, 3, 2, 1, 4, 2],
    "Quantity": [1, 3, 2, 1, 2, 1, 1, 1, None, 2, 3],
    "OrderDate": [
        "2026-01-05", "2026-01-08", "2026-01-15", "2026-02-02", "2026-02-10",
        "2026-02-18", "2026-03-01", "2026-03-05", "2026-03-12", "2026-03-20",
        "2026-01-08",
    ],
    "Status": [
        "Completed", "Completed", "Cancelled", "Completed", "Completed",
        "Completed", "Completed", "Completed", "Completed", "Cancelled",
        "Completed",
    ],
})


# =============================================================================
# SECTION 02: INITIAL DATA PROFILING
# =============================================================================

print("=== 2.1 Dataset Shapes & Sample Records ===")
print(orders.head(5))
print(orders.tail(3))
print(f"Customers shape: {customers.shape}")
print(f"Products shape:  {products.shape}")
print(f"Orders shape:    {orders.shape}")

print("\n=== 2.2 Orders Schema & Missing Values ===")
print("Columns:", orders.columns.tolist())
print(orders.dtypes)
print("Missing values:\n", orders.isnull().sum())

print("\n=== 2.3 Product Price Statistics ===")
print(f"Mean: {products['UnitPrice'].mean():.2f}")
print(f"Min:  {products['UnitPrice'].min()}")
print(f"Max:  {products['UnitPrice'].max()}")


# =============================================================================
# SECTION 03: DATA SELECTION & FILTERING (LOC & ILOC)
# =============================================================================

orders_subset = orders.iloc[0:4, 0:3]

high_qty_completed = orders.loc[
    (orders["Status"] == "Completed") & (orders["Quantity"] >= 2),
    ["OrderID", "CustomerID", "Quantity"],
]

customers_indexed = customers.copy().set_index("CustomerID")
selected_by_label = customers_indexed.loc[[102, 105]]
selected_by_pos = customers_indexed.iloc[[1, 3]]

products_adjusted = products.copy()
products_adjusted["UnitPrice"] = products_adjusted["UnitPrice"].astype(float)
products_adjusted.loc[products_adjusted["Category"] == "Accessories", "UnitPrice"] *= 1.10


# =============================================================================
# SECTION 04: DATA CLEANING & VALIDATION
# =============================================================================

duplicate_order_count = orders["OrderID"].duplicated().sum()
clean_orders = orders.drop_duplicates(subset=["OrderID"], keep="first").copy()

clean_orders["OrderDate"] = pd.to_datetime(clean_orders["OrderDate"])
clean_orders["Quantity"] = clean_orders["Quantity"].astype("Int64")

rejected_orders = clean_orders[clean_orders["Quantity"].isnull()].copy()

valid_orders = clean_orders[
    clean_orders["Quantity"].notnull() & (clean_orders["Quantity"] > 0)
].copy()
valid_orders["OrderMonth"] = valid_orders["OrderDate"].dt.strftime("%Y-%m")

assert valid_orders["OrderID"].is_unique, "Duplicate OrderID found in valid_orders"
assert customers["CustomerID"].is_unique, "Duplicate CustomerID found in customers"
assert products["ProductID"].is_unique, "Duplicate ProductID found in products"


# =============================================================================
# SECTION 05: RELATIONAL JOINS & ENRICHMENT
# =============================================================================

orders_with_customers = pd.merge(
    valid_orders,
    customers,
    on="CustomerID",
    how="left",
    indicator=True,
    validate="many_to_one",
)

unmatched_orders = orders_with_customers.loc[
    orders_with_customers["_merge"] == "left_only",
    ["OrderID", "CustomerID"],
].copy()

orders_with_customers["CustomerName"] = orders_with_customers["CustomerName"].fillna("Unknown")
orders_with_customers["City"] = orders_with_customers["City"].fillna("Unknown")
orders_with_customers.drop(columns=["_merge"], inplace=True)

enriched_orders = orders_with_customers.merge(
    products,
    on="ProductID",
    how="left",
    validate="many_to_one",
)

inactive_customers = customers.merge(
    valid_orders,
    on="CustomerID",
    how="left",
    indicator=True,
)
inactive_customers = inactive_customers.loc[
    inactive_customers["_merge"] == "left_only",
    ["CustomerID", "CustomerName"],
]


# =============================================================================
# SECTION 06: REVENUE CALCULATION & AGGREGATIONS
# =============================================================================

enriched_orders["Revenue"] = enriched_orders["Quantity"] * enriched_orders["UnitPrice"]
completed_orders = enriched_orders[enriched_orders["Status"] == "Completed"].copy()

city_summary = (
    completed_orders.groupby("City")
    .agg(
        Orders_Count=("OrderID", "count"),
        Total_Quantity=("Quantity", "sum"),
        Total_Revenue=("Revenue", "sum"),
        Avg_Revenue=("Revenue", "mean"),
    )
    .reset_index()
)

category_revenue = (
    completed_orders.groupby("Category")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

customer_revenue = (
    completed_orders.groupby(["CustomerID", "CustomerName"])["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)
top_3_customers = customer_revenue.head(3)

total_completed_revenue = completed_orders["Revenue"].sum()
assert city_summary["Total_Revenue"].sum() == total_completed_revenue
assert category_revenue["Revenue"].sum() == total_completed_revenue
assert customer_revenue["Revenue"].sum() == total_completed_revenue


# =============================================================================
# SECTION 07: PIVOT TABLES, CONCATENATION & RESHAPING
# =============================================================================

city_category_pivot = pd.pivot_table(
    completed_orders,
    index="City",
    columns="Category",
    values="Revenue",
    aggfunc="sum",
    fill_value=0,
).reset_index()

city_category_pivot_totals = pd.pivot_table(
    completed_orders,
    index="City",
    columns="Category",
    values="Revenue",
    aggfunc="sum",
    fill_value=0,
    margins=True,
).reset_index()

monthly_qty_pivot = pd.pivot_table(
    completed_orders,
    index="OrderMonth",
    columns="Category",
    values="Quantity",
    aggfunc="sum",
    fill_value=0,
).reset_index()

jan_orders = completed_orders[completed_orders["OrderMonth"] == "2026-01"]
feb_orders = completed_orders[completed_orders["OrderMonth"] == "2026-02"]
mar_orders = completed_orders[completed_orders["OrderMonth"] == "2026-03"]

recombined_orders = (
    pd.concat([jan_orders, feb_orders, mar_orders], ignore_index=True)
    .sort_values("OrderID")
    .reset_index(drop=True)
)
original_sorted = completed_orders.sort_values("OrderID").reset_index(drop=True)
assert recombined_orders.equals(original_sorted)

monthly_qty_long = (
    monthly_qty_pivot.melt(
        id_vars="OrderMonth",
        var_name="Category",
        value_name="TotalQuantity",
    )
    .query("TotalQuantity != 0")
    .sort_values(["OrderMonth", "Category"])
    .reset_index(drop=True)
)
assert monthly_qty_long["TotalQuantity"].sum() == completed_orders["Quantity"].sum()


# =============================================================================
# SECTION 08: PARQUET & CSV EXPORT + INTEGRITY VERIFICATION
# =============================================================================

parquet_path = "completed_orders.parquet"
csv_path = "completed_orders.csv"

completed_orders.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
completed_orders.to_csv(csv_path, index=False)

parquet_df = pd.read_parquet(parquet_path)
pd.testing.assert_frame_equal(
    completed_orders.sort_values("OrderID").reset_index(drop=True),
    parquet_df.sort_values("OrderID").reset_index(drop=True),
)

selected_cols_df = pd.read_parquet(parquet_path, columns=["OrderID", "City", "Revenue"])

parquet_size = os.path.getsize(parquet_path)
csv_size = os.path.getsize(csv_path)
print(f"\n=== 8.1 Storage Comparison ===")
print(f"Parquet size: {parquet_size} bytes | CSV size: {csv_size} bytes")


# =============================================================================
# SECTION 09: REUSABLE PIPELINE FUNCTION & OUTPUT ARTIFACTS
# =============================================================================

def build_city_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Return city-level order count, total quantity, and total revenue sorted descending."""
    return (
        data.groupby("City")
        .agg(
            OrderCount=("OrderID", "count"),
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
        )
        .reset_index()
        .sort_values(by="TotalRevenue", ascending=False)
    )


city_summary_output = build_city_summary(completed_orders)
city_summary_output.to_parquet("city_summary.parquet", engine="pyarrow", index=False)
rejected_orders.to_csv("rejected_orders.csv", index=False)
unmatched_orders.to_csv("unmatched_orders.csv", index=False)

print("\n=== 9.1 Final Pipeline Summary ===")
print(f"Source order rows:         {len(orders)}")
print(f"Duplicate rows removed:    {duplicate_order_count}")
print(f"Rejected quantity rows:    {len(rejected_orders)}")
print(f"Unmatched valid orders:    {len(unmatched_orders)}")
print(f"Completed orders:          {len(completed_orders)}")
print(f"Total completed revenue:   {total_completed_revenue}")
