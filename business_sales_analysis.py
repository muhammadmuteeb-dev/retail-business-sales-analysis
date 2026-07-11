import pandas as pd
import numpy as np
import os
import logging as lg
import matplotlib.pyplot as plt
import seaborn as sns

lg.basicConfig(
    level=lg.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)
logger = lg.getLogger(__name__)

rules = {
    "input_file": "./assets/retail_business_sales.csv",
    "output_FileExcel": "./output/retail_business_sales.xlsx",
    "Output_csvFile": "./output/retail_business_sales.csv",
    "Chart_file": "./output/charts/",
    "charts_folder": "./output/charts/",
    "high_sales_limit": 100_000,
    "mid_sales_limit": 50_000,
}


def load_data(filePath: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(filePath)
        logger.info(f"Data loaded successfully. Columns: {df.columns.tolist()}")
        logger.info(f"First 10 rows:\n{df.head(10)}")
        logger.info(f"Data info:\n{df.info()}")
        logger.info(f"Summary statistics:\n{df.describe()}")
        return df
    except Exception as e:
        logger.error(f"Failed to load {filePath}: {e}")
        raise


def data_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"Empty values:\n\n {df.isnull()}")
    logger.info(f"Sum of Empty values:\n\n {df.isnull().sum()}")
    df["Customer_Name"].fillna("Unknown", inplace=True)
    df["Unit_Price"].fillna(df["Unit_Price"].median(), inplace=True)
    logger.info(f"After filling the missing values: {df.isnull().sum()}")
    logger.info("\n========== Data Cleaning ==========")
    dup_before = df.duplicated().sum()
    logger.info(f"Duplicates before: {dup_before}")
    df.drop_duplicates(inplace=True)
    dup_after = df.duplicated().sum()
    logger.info(f"Duplicates after: {dup_after}")

    null_counts = df.isnull().sum()
    logger.info(f"Null values per column:\n{null_counts[null_counts > 0]}")

    numeric_cols = df.select_dtypes(include='number').columns
    neg_rows = df[(df[numeric_cols] < 0).any(axis=1)]
    logger.info(f"Rows with negative values before: {len(neg_rows)}")
    df[numeric_cols] = df[numeric_cols].abs()
    neg_rows_after = df[(df[numeric_cols] < 0).any(axis=1)]
    logger.info(f"Rows with negative values after: {len(neg_rows_after)}")

    logger.info("\nOutlier counts per numeric column:")
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        logger.info(f"  {col}: {len(outliers)} outliers")

    text_cols = df.select_dtypes(include='object').columns
    logger.info(f"Standardizing text columns: {text_cols.tolist()}")
    for col in text_cols:
        df[col] = df[col].str.strip().str.lower()

    return df


def feature_engineering(df: pd.DataFrame):
    logger.info("\n========== Feature Engineering ==========")
    result_features = {}

    result_features["net_revenue"] = df["Sales"].sum()
    df["Profit_Margin"] = (df["Profit"] / df["Sales"]) * 100
    df["Cost_Margin"] = (df["Cost"] / df["Sales"]) * 100

    df["After_discount_Amount"] = df["Unit_Price"] * df["Discount"]
    result_features["Revenue_After_Discount"] = df["After_discount_Amount"].sum()
    logger.info(f"Total revenue after discount: {result_features['Revenue_After_Discount']:.2f}")

    customer_spending = df.groupby("Customer_ID")["Sales"].sum()
    customer_orders = df.groupby("Customer_ID").size()
    avg_rating = df.groupby("Customer_ID")["Customer_Rating"].mean()
    return_rate = df.groupby("Customer_ID")["Returned"].apply(lambda x: (x == "Yes").mean() * 100)

    df["Total_Customer_spending"] = df["Customer_ID"].map(customer_spending)
    df["Total_Customer_orders"] = df["Customer_ID"].map(customer_orders)
    df["Average_Order_Customer"] = df["Total_Customer_spending"] / df["Total_Customer_orders"]
    df["Avg_Customer_Rating"] = df["Customer_ID"].map(avg_rating)
    result_features["customer_spending"] = customer_spending
    result_features["customer_orders"] = customer_orders
    result_features["avg_rating"] = avg_rating
    result_features["return_rate"] = return_rate

    df["Age_Group"] = pd.cut(
        df["Customer_Age"],
        bins=[0, 18, 30, 45, 60, 100],
        labels=["Teen", "Young Adult", "Adult", "Middle Age", "Senior"]
    )

    df["Delivery_Speed"] = np.where(df["Delivery_Time"] <= 3, "Fast", "Slow")
    df["Shipping_Cost_Per_Unit"] = df["Shipping_Cost"] / df["Quantity"]
    df["Delivery_Efficiency"] = df["Sales"] / df["Delivery_Time"]
    df["Delivery_Status"] = np.where(df["Delivery_Time"] <= 5, "On Time", "Delayed")

    df["Order_Date"] = pd.to_datetime(df["Order_Date"])
    df["Year"] = df["Order_Date"].dt.year
    df["Month"] = df["Order_Date"].dt.month_name()
    df["Day"] = df["Order_Date"].dt.day_name()
    df["Quarter"] = df["Order_Date"].dt.quarter

    logger.info("Feature engineering completed.")
    return df, result_features


def business_kpis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Business KPIs ==========")
    kpis = {}

    kpis["Total_Revenue"] = df["Sales"].sum()
    kpis["Average_Revenue"] = df["Sales"].mean()
    kpis["Max_Revenue"] = df["Sales"].max()
    kpis["Min_Revenue"] = df["Sales"].min()
    logger.info(f"Revenue: Total={kpis['Total_Revenue']:.2f}, Avg={kpis['Average_Revenue']:.2f}, Max={kpis['Max_Revenue']:.2f}, Min={kpis['Min_Revenue']:.2f}")

    kpis["Total_Profit"] = df["Profit"].sum()
    kpis["Average_Profit"] = df["Profit"].mean()
    kpis["Max_Profit"] = df["Profit"].max()
    kpis["Min_Profit"] = df["Profit"].min()
    logger.info(f"Profit: Total={kpis['Total_Profit']:.2f}, Avg={kpis['Average_Profit']:.2f}, Max={kpis['Max_Profit']:.2f}, Min={kpis['Min_Profit']:.2f}")

    kpis["Overall_Profit_Margin"] = (kpis["Total_Profit"] / kpis["Total_Revenue"]) * 100
    kpis["Average_Customer_Spend"] = df["Total_Customer_spending"].mean()
    logger.info(f"Avg customer spend: {kpis['Average_Customer_Spend']:.2f}")

    kpis["Total_Orders"] = len(df)
    kpis["Average_Order_Value"] = kpis["Total_Revenue"] / kpis["Total_Orders"]
    logger.info(f"Orders: Total={kpis['Total_Orders']}, Avg Order Value={kpis['Average_Order_Value']:.2f}")

    kpis["Average_Delivery_Time"] = df["Delivery_Time"].mean()
    kpis["All_Days_Delivery_Time"] = df["Delivery_Time"].sum()
    logger.info(f"Avg delivery time: {kpis['Average_Delivery_Time']:.2f}, total days: {kpis['All_Days_Delivery_Time']}")

    kpis["Average_Customer_Rating"] = df["Customer_Rating"].mean()
    kpis["Sum_Customer_Rating"] = df["Customer_Rating"].sum()
    logger.info(f"Avg rating: {kpis['Average_Customer_Rating']:.2f}, sum: {kpis['Sum_Customer_Rating']:.2f}")

    return kpis


def product_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Product Analysis ==========")
    results = {}

    results["top10"] = df.groupby("Product")["Sales"].sum().sort_values(ascending=False).head(10)
    results["worst10"] = df.groupby("Product")["Sales"].sum().sort_values().head(10)
    logger.info(f"Top 10 products:\n{results['top10']}")
    logger.info(f"Worst 10 products:\n{results['worst10']}")

    results["Most_profitable_products"] = df.groupby("Product")["Profit"].sum().sort_values(ascending=False).head(5)
    results["Least_profitable_products"] = df.groupby("Product")["Profit"].sum().sort_values().head(5)
    logger.info(f"Most profitable:\n{results['Most_profitable_products']}")
    logger.info(f"Least profitable:\n{results['Least_profitable_products']}")

    results["Highest_Discount_Products"] = df.groupby("Product")["Discount"].mean().sort_values(ascending=False).head(10)
    results["Lowest_Discount_Products"] = df.groupby("Product")["Discount"].mean().sort_values().head(10)
    logger.info(f"Highest discount products:\n{results['Highest_Discount_Products']}")
    logger.info(f"Lowest discount products:\n{results['Lowest_Discount_Products']}")

    results["Category_Wise_Revenue"] = df.groupby("Category")["Sales"].sum()
    results["Category_Wise_Profit"] = df.groupby("Category")["Profit"].sum()
    results["Category_Wise_Return_Rate"] = df.groupby("Category")["Returned"].apply(lambda x: (x == "Yes").mean() * 100)
    logger.info(f"Category Revenue:\n{results['Category_Wise_Revenue']}")
    logger.info(f"Category Profit:\n{results['Category_Wise_Profit']}")
    logger.info(f"Category Return Rate:\n{results['Category_Wise_Return_Rate']}")

    return results


def customer_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Customer Analysis ==========")
    results = {}

    results["top20_customers"] = df.groupby(["Customer_ID", "Customer_Name"])["Sales"].sum().sort_values(ascending=False).head(20)
    logger.info(f"Top 20 customers:\n{results['top20_customers']}")

    repeat = df.groupby("Customer_ID").size()
    results["repeat_customers"] = repeat[repeat > 1]
    logger.info(f"Repeat customers (count): {len(results['repeat_customers'])}")

    results["High_value_customers"] = df.groupby("Customer_ID")["Sales"].sum().sort_values(ascending=False)
    logger.info(f"High value customers:\n{results['High_value_customers'].head(10)}")

    age_group_sales_sum = df.groupby("Age_Group")["Sales"].sum()
    age_group_sales_avg = df.groupby("Age_Group")["Sales"].mean()
    age_group_qty_sum = df.groupby("Age_Group")["Quantity"].sum()
    results["Age_group_sales_sum"] = age_group_sales_sum
    results["Age_group_sales_avg"] = age_group_sales_avg
    results["Age_group_qty_sum"] = age_group_qty_sum
    logger.info(f"Age group sales sum:\n{age_group_sales_sum}")
    logger.info(f"Age group sales avg:\n{age_group_sales_avg}")
    logger.info(f"Age group quantity sum:\n{age_group_qty_sum}")

    results["Gender_sales_sum"] = df.groupby("Gender")["Sales"].sum()
    results["Gender_sales_avg"] = df.groupby("Gender")["Sales"].mean()
    logger.info(f"Gender sales sum:\n{results['Gender_sales_sum']}")
    logger.info(f"Gender sales avg:\n{results['Gender_sales_avg']}")

    df["Customer_Segmentation"] = np.where(
        df["Sales"] >= rules["high_sales_limit"], "High_Sales",
        np.where(df["Sales"] >= rules["mid_sales_limit"], "Medium_Sales", "Low_Sales")
    )
    results["Customer_Segmentation"] = df["Customer_Segmentation"].value_counts()
    logger.info(f"Customer segments:\n{results['Customer_Segmentation']}")

    return results


def regional_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Regional Analysis ==========")
    results = {}

    agg_dict = {
        "Quantity": ["sum", "mean"],
        "Unit_Price": ["sum", "mean"],
        "Discount": ["sum", "mean"],
        "Sales": ["sum", "mean"],
        "Cost": ["sum", "mean"],
        "Profit": ["sum", "mean"],
        "Shipping_Cost": ["sum", "mean"],
        "Payment_Method": "count",
    }

    results["Country_Wise"] = df.groupby("Country").agg(agg_dict)
    results["City_Wise"] = df.groupby("City").agg(agg_dict)
    results["Region_Wise"] = df.groupby("Region").agg(agg_dict)

    logger.info("Country-wise summary:\n" + str(results["Country_Wise"].head()))
    logger.info("City-wise summary:\n" + str(results["City_Wise"].head()))
    logger.info("Region-wise summary:\n" + str(results["Region_Wise"].head()))

    city_sales = df.groupby("City")["Sales"].sum()
    region_sales = df.groupby("Region")["Sales"].sum()
    results["City_Sales"] = city_sales
    results["Region_Sales"] = region_sales

    best_city = city_sales.idxmax()
    worst_city = city_sales.idxmin()
    best_region = region_sales.idxmax()
    worst_region = region_sales.idxmin()
    logger.info(f"Best city: {best_city} (sales: {city_sales.max():.2f})")
    logger.info(f"Worst city: {worst_city} (sales: {city_sales.min():.2f})")
    logger.info(f"Best region: {best_region} (sales: {region_sales.max():.2f})")
    logger.info(f"Worst region: {worst_region} (sales: {region_sales.min():.2f})")

    return results


def advanced_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Advanced Analysis ==========")
    results = {}

    results["monthly_sales"] = df.groupby("Month")["Sales"].sum()
    results["monthly_profit"] = df.groupby("Month")["Profit"].sum()
    results["quarterly_sales"] = df.groupby("Quarter")["Sales"].sum()
    results["yearly_sales"] = df.groupby("Year")["Sales"].sum()
    results["revenue_growth"] = results["monthly_sales"].pct_change() * 100
    results["profit_growth"] = results["monthly_profit"].pct_change() * 100
    logger.info(f"Monthly sales:\n{results['monthly_sales']}")
    logger.info(f"Revenue growth:\n{results['revenue_growth']}")

    results["total_returns"] = (df["Returned"] == "Yes").sum()
    results["category_return_rate"] = df.groupby("Category")["Returned"].apply(lambda x: (x == "Yes").mean() * 100).sort_values(ascending=False)
    results["returned_vs_nonreturned"] = df["Returned"].value_counts()
    logger.info(f"Total returns: {results['total_returns']}")
    logger.info(f"Category return rate:\n{results['category_return_rate']}")

    results["avg_delivery_time"] = df["Delivery_Time"].mean()
    results["fast_deliveries"] = (df["Delivery_Time"] <= 3).sum()
    results["fast_delivery_percentage"] = (df["Delivery_Time"] <= 3).mean() * 100
    results["late_deliveries"] = (df["Delivery_Time"] > 3).sum()
    results["late_delivery_percentage"] = (df["Delivery_Time"] > 3).mean() * 100
    logger.info(f"Avg delivery time: {results['avg_delivery_time']:.2f}")
    logger.info(f"Fast deliveries: {results['fast_deliveries']} ({results['fast_delivery_percentage']:.2f}%)")
    logger.info(f"Late deliveries: {results['late_deliveries']} ({results['late_delivery_percentage']:.2f}%)")

    corr_cols = ["Sales", "Profit", "Discount", "Quantity", "Delivery_Time", "Customer_Rating"]
    corr_matrix = df[corr_cols].corr()
    results["correlation"] = corr_matrix
    logger.info("Correlation matrix:\n" + str(corr_matrix))

    return results


def visualization(df: pd.DataFrame, product_res: dict, regional_res: dict,
                  advanced_res: dict, customer_res: dict, save_folder: str):
    logger.info("\n========== Generating Visualizations ==========")
    os.makedirs(save_folder, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    fig_size = (12, 6)

    # 1. Top 10 Products
    plt.figure(figsize=fig_size)
    top10 = product_res["top10"].reset_index()
    sns.barplot(data=top10, x="Sales", y="Product", palette="Blues_r")
    plt.title("Top 10 Products by Total Sales", fontweight="bold")
    plt.xlabel("Total Sales ($)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}01_top_products.png", dpi=150)
    plt.close()

    # 2. Worst 10 Products
    plt.figure(figsize=fig_size)
    worst10 = product_res["worst10"].reset_index()
    sns.barplot(data=worst10, x="Sales", y="Product", palette="Reds_r")
    plt.title("Worst 10 Products by Total Sales", fontweight="bold")
    plt.xlabel("Total Sales ($)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}02_worst_products.png", dpi=150)
    plt.close()

    # 3. Most profitable products
    plt.figure(figsize=fig_size)
    prof = product_res["Most_profitable_products"].reset_index()
    sns.barplot(data=prof, x="Profit", y="Product", palette="Greens_r")
    plt.title("Most Profitable Products", fontweight="bold")
    plt.xlabel("Profit ($)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}03_most_profitable.png", dpi=150)
    plt.close()

    # 4. Least profitable products
    plt.figure(figsize=fig_size)
    least = product_res["Least_profitable_products"].reset_index()
    sns.barplot(data=least, x="Profit", y="Product", palette="Oranges_r")
    plt.title("Least Profitable Products", fontweight="bold")
    plt.xlabel("Profit ($)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}04_least_profitable.png", dpi=150)
    plt.close()

    # 5. City-wise sales
    plt.figure(figsize=fig_size)
    city_sales = regional_res["City_Sales"].reset_index()
    sns.barplot(data=city_sales, x="City", y="Sales", palette="Set2")
    plt.title("City-wise Sales Performance", fontweight="bold")
    plt.xlabel("City")
    plt.ylabel("Total Sales ($)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{save_folder}05_city_sales.png", dpi=150)
    plt.close()

    # 6. Region-wise sales
    plt.figure(figsize=fig_size)
    region_sales = regional_res["Region_Sales"].reset_index()
    sns.barplot(data=region_sales, x="Region", y="Sales", palette="Set3")
    plt.title("Region-wise Sales Performance", fontweight="bold")
    plt.xlabel("Region")
    plt.ylabel("Total Sales ($)")
    plt.tight_layout()
    plt.savefig(f"{save_folder}06_region_sales.png", dpi=150)
    plt.close()

    # 7. Monthly sales trend
    monthly = df.groupby(df["Order_Date"].dt.month)["Sales"].sum().reset_index()
    monthly.columns = ["Month", "Sales"]
    plt.figure(figsize=fig_size)
    sns.lineplot(data=monthly, x="Month", y="Sales", marker="o", color="steelblue", linewidth=2.5)
    plt.title("Monthly Sales Trend", fontweight="bold")
    plt.xlabel("Month")
    plt.ylabel("Total Sales ($)")
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(f"{save_folder}07_monthly_trend.png", dpi=150)
    plt.close()

    # 8. Monthly profit
    monthly_profit = advanced_res["monthly_profit"].reset_index()
    plt.figure(figsize=fig_size)
    sns.barplot(data=monthly_profit, x="Month", y="Profit", palette="Blues_d")
    plt.title("Monthly Profit", fontweight="bold")
    plt.xlabel("Month")
    plt.ylabel("Profit ($)")
    plt.tight_layout()
    plt.savefig(f"{save_folder}08_monthly_profit.png", dpi=150)
    plt.close()

    # 9. Profit margin by region (boxplot)
    plt.figure(figsize=fig_size)
    sns.boxplot(data=df, x="Region", y="Profit_Margin", palette="Set3")
    plt.title("Profit Margin Distribution by Region", fontweight="bold")
    plt.xlabel("Region")
    plt.ylabel("Profit Margin (%)")
    plt.tight_layout()
    plt.savefig(f"{save_folder}09_profit_margin_region.png", dpi=150)
    plt.close()

    # 10. Customer segmentation pie
    seg_counts = customer_res["Customer_Segmentation"]
    plt.figure(figsize=(7, 7))
    plt.pie(seg_counts.values, labels=seg_counts.index, autopct="%1.1f%%",
            startangle=140, colors=sns.color_palette("pastel"))
    plt.title("Customer Segmentation", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_folder}10_customer_segments.png", dpi=150)
    plt.close()

    # 11. Correlation heatmap
    corr = advanced_res["correlation"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, square=True)
    plt.title("Feature Correlation Heatmap", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_folder}11_correlation_heatmap.png", dpi=150)
    plt.close()

    logger.info(f"All charts saved to {save_folder}")


def export_reports(df: pd.DataFrame, kpis: dict, product_res: dict, regional_res: dict,
                   advanced_res: dict, customer_res: dict, excel_path: str, csv_path: str):
    logger.info("\n========== Exporting Reports ==========")
    os.makedirs(os.path.dirname(excel_path), exist_ok=True)

    kpi_df = pd.DataFrame({
        "Metric": [
            "Total Sales", "Total Profit", "Average Sales", "Average Profit",
            "Average Customer Rating", "Sum of Customer Rating",
            "Average Delivery Time", "Total Delivery Days",
            "Average Order Value", "Total Orders", "Overall Profit Margin %"
        ],
        "Value": [
            kpis["Total_Revenue"], kpis["Total_Profit"],
            kpis["Average_Revenue"], kpis["Average_Profit"],
            kpis["Average_Customer_Rating"], kpis["Sum_Customer_Rating"],
            kpis["Average_Delivery_Time"], kpis["All_Days_Delivery_Time"],
            kpis["Average_Order_Value"], kpis["Total_Orders"],
            kpis["Overall_Profit_Margin"]
        ]
    })
    kpi_df["Value"] = kpi_df["Value"].round(2)

    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
            kpi_df.to_excel(writer, sheet_name="Business_KPIs", index=False)

            product_res["top10"].to_excel(writer, sheet_name="Top_10_Products")
            product_res["worst10"].to_excel(writer, sheet_name="Worst_10_Products")
            product_res["Category_Wise_Revenue"].to_excel(writer, sheet_name="Category_Revenue")
            product_res["Category_Wise_Profit"].to_excel(writer, sheet_name="Category_Profit")
            product_res["Category_Wise_Return_Rate"].to_excel(writer, sheet_name="Category_Return_Rate")

            regional_res["Region_Wise"].to_excel(writer, sheet_name="Region_Analysis")
            regional_res["City_Wise"].to_excel(writer, sheet_name="City_Analysis")

            advanced_res["monthly_sales"].to_excel(writer, sheet_name="Monthly_Sales")
            advanced_res["monthly_profit"].to_excel(writer, sheet_name="Monthly_Profit")
            advanced_res["yearly_sales"].to_excel(writer, sheet_name="Yearly_Sales")
            advanced_res["profit_growth"].to_excel(writer, sheet_name="Profit_Growth")
            advanced_res["correlation"].to_excel(writer, sheet_name="Correlation_Matrix")

            customer_res["top20_customers"].to_excel(writer, sheet_name="Top_20_Customers")
            customer_res["Customer_Segmentation"].to_excel(writer, sheet_name="Customer_Segments")
            customer_res["Age_group_sales_sum"].to_excel(writer, sheet_name="Age_Group_Sales")

        logger.info(f"Excel report saved: {excel_path}")

        df.to_csv(csv_path, index=False)
        logger.info(f"CSV saved: {csv_path}")

    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise


def main():
    try:
        df = load_data(rules["input_file"])
        df = data_cleaning(df)
        df, _ = feature_engineering(df)
        kpis = business_kpis(df)
        product_res = product_analysis(df)
        customer_res = customer_analysis(df)
        regional_res = regional_analysis(df)
        advanced_res = advanced_analysis(df)

        visualization(df, product_res, regional_res, advanced_res,
                      customer_res, rules["charts_folder"])

        export_reports(df, kpis, product_res, regional_res, advanced_res,
                       customer_res, rules["output_FileExcel"], rules["Output_csvFile"])

        logger.info("=== Pipeline completed successfully ===")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()