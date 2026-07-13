import pandas as pd
import numpy as np
import os
import logging as lg
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick

# ------------------ CONFIGURATION ------------------
EXCHANGE_RATE = 277.770   # 1 USD = 277.770 PKR
PKR_SYMBOL = "Rs."
USD_SYMBOL = "$"

lg.basicConfig(
    level=lg.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)
logger = lg.getLogger(__name__)

rules = {
    "input_file": "./assets/retail_business_sales.csv",
    "output_FileExcel": "./output/retail_business_sales.xlsx",
    "Output_csvFile": "./output/retail_business_sales.csv",
    "charts_folder": "./output/charts/",
    "high_sales_limit": 100_000,   # in PKR
    "mid_sales_limit": 50_000,
}

# ------------------ DATA LOADING ------------------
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

# ------------------ DATA CLEANING ------------------
def data_cleaning(df: pd.DataFrame) -> pd.DataFrame:

    try:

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
    except Exception as e:
        logger.info(f"Data Cleaning failed: {e}", exc_info=True)
        raise

# ------------------ FEATURE ENGINEERING ------------------
def feature_engineering(df: pd.DataFrame):

    try:

      logger.info("\n\n\n\n=============== Feature Engineering ===============")
      result_features = {}
  
      result_features["net_revenue"] = df["Sales"].sum()   # PKR
      df["Profit_Margin"] = (df["Profit"] / df["Sales"]) * 100
      df["Cost_Margin"] = (df["Cost"] / df["Sales"]) * 100
  
      df["After_discount_Amount"] = df["Unit_Price"] * df["Discount"]
      result_features["Revenue_After_Discount"] = df["After_discount_Amount"].sum()
      logger.info(f"Total revenue after discount (PKR): {result_features['Revenue_After_Discount']:.2f}")
  
      customer_spending = df.groupby("Customer_ID")["Sales"].sum()   # PKR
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

    except Exception as e:
        logger.info(f"Feature Engineering failed: {e}", exc_info=True)
    

# ------------------ BUSINESS KPIs (both PKR and USD) ------------------
def business_kpis(df: pd.DataFrame) -> dict:
    
    try:

      logger.info("\n\n\n=============== Business KPIs ===============\n\n")
      kpis = {}

      # ---- PKR values (original) ----
      kpis["Total_Revenue_PKR"] = df["Sales"].sum()
      kpis["Average_Revenue_PKR"] = df["Sales"].mean()
      kpis["Max_Revenue_PKR"] = df["Sales"].max()
      kpis["Min_Revenue_PKR"] = df["Sales"].min()

      df["Sales_USD"] = df["Sales"] / EXCHANGE_RATE

      kpis["Total_Profit_PKR"] = df["Profit"].sum()
      kpis["Average_Profit_PKR"] = df["Profit"].mean()
      kpis["Max_Profit_PKR"] = df["Profit"].max()
      kpis["Min_Profit_PKR"] = df["Profit"].min()
  
      # ---- USD equivalents (divide by exchange rate) ----
      kpis["Total_Revenue_USD"] = kpis["Total_Revenue_PKR"] / EXCHANGE_RATE
      kpis["Average_Revenue_USD"] = kpis["Average_Revenue_PKR"] / EXCHANGE_RATE
      kpis["Max_Revenue_USD"] = kpis["Max_Revenue_PKR"] / EXCHANGE_RATE
      kpis["Min_Revenue_USD"] = kpis["Min_Revenue_PKR"] / EXCHANGE_RATE
  
      kpis["Total_Profit_USD"] = kpis["Total_Profit_PKR"] / EXCHANGE_RATE
      kpis["Average_Profit_USD"] = kpis["Average_Profit_PKR"] / EXCHANGE_RATE
      kpis["Max_Profit_USD"] = kpis["Max_Profit_PKR"] / EXCHANGE_RATE
      kpis["Min_Profit_USD"] = kpis["Min_Profit_PKR"] / EXCHANGE_RATE
  
      # Derived metrics
      kpis["Overall_Profit_Margin"] = (kpis["Total_Profit_PKR"] / kpis["Total_Revenue_PKR"]) * 100
  
      kpis["Average_Customer_Spend_PKR"] = df["Total_Customer_spending"].mean()
      kpis["Average_Customer_Spend_USD"] = kpis["Average_Customer_Spend_PKR"] / EXCHANGE_RATE
  
      kpis["Total_Orders"] = len(df)
      kpis["Average_Order_Value_PKR"] = kpis["Total_Revenue_PKR"] / kpis["Total_Orders"]
      kpis["Average_Order_Value_USD"] = kpis["Average_Order_Value_PKR"] / EXCHANGE_RATE
  
      kpis["Average_Delivery_Time"] = df["Delivery_Time"].mean()
      kpis["All_Days_Delivery_Time"] = df["Delivery_Time"].sum()
      kpis["Average_Customer_Rating"] = df["Customer_Rating"].mean()
      kpis["Sum_Customer_Rating"] = df["Customer_Rating"].sum()
      
      # Log both currencies
      logger.info(f"Revenue (PKR): Total={kpis['Total_Revenue_PKR']:.2f}, Avg={kpis['Average_Revenue_PKR']:.2f}, "
                  f"Max={kpis['Max_Revenue_PKR']:.2f}, Min={kpis['Min_Revenue_PKR']:.2f}")
      logger.info(f"Revenue (USD): Total={kpis['Total_Revenue_USD']:.2f}, Avg={kpis['Average_Revenue_USD']:.2f}, "
                  f"Max={kpis['Max_Revenue_USD']:.2f}, Min={kpis['Min_Revenue_USD']:.2f}")
      logger.info(f"Profit (PKR): Total={kpis['Total_Profit_PKR']:.2f}, Avg={kpis['Average_Profit_PKR']:.2f}, "
                  f"Max={kpis['Max_Profit_PKR']:.2f}, Min={kpis['Min_Profit_PKR']:.2f}")
      logger.info(f"Profit (USD): Total={kpis['Total_Profit_USD']:.2f}, Avg={kpis['Average_Profit_USD']:.2f}, "
                  f"Max={kpis['Max_Profit_USD']:.2f}, Min={kpis['Min_Profit_USD']:.2f}")
      logger.info(f"Avg customer spend: {kpis['Average_Customer_Spend_PKR']:.2f} PKR / {kpis['Average_Customer_Spend_USD']:.2f} USD")
      logger.info(f"Orders: Total={kpis['Total_Orders']}, Avg Order Value: {kpis['Average_Order_Value_PKR']:.2f} PKR / {kpis['Average_Order_Value_USD']:.2f} USD")
      logger.info(f"Avg delivery time: {kpis['Average_Delivery_Time']:.2f}, total days: {kpis['All_Days_Delivery_Time']}")
      logger.info(f"Avg rating: {kpis['Average_Customer_Rating']:.2f}, sum: {kpis['Sum_Customer_Rating']:.2f}")
  
      return kpis

    except Exception as e:
        logger.info(f"Business_kpis failed: {e}", exc_info=True)
    

# ------------------ PRODUCT ANALYSIS (PKR + USD) ------------------
def product_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n\n\n\n================ Product Analysis ===============\n")
    results = {}
    try:
        # Top 10 by Sales
        top10_pkr = df.groupby("Product")["Sales"].sum().sort_values(ascending=False).head(10)
        results["top10"] = top10_pkr
        results["top10_USD"] = top10_pkr / EXCHANGE_RATE
        logger.info(f"Top 10 products (PKR):\n{top10_pkr}")
        logger.info(f"Top 10 products (USD):\n{results['top10_USD']}")

        # Worst 10 by Sales
        worst10_pkr = df.groupby("Product")["Sales"].sum().sort_values().head(10)
        results["worst10"] = worst10_pkr
        results["worst10_USD"] = worst10_pkr / EXCHANGE_RATE
        logger.info(f"Worst 10 products (PKR):\n{worst10_pkr}")
        logger.info(f"Worst 10 products (USD):\n{results['worst10_USD']}")

        # Most profitable
        most_profit_pkr = df.groupby("Product")["Profit"].sum().sort_values(ascending=False).head(5)
        results["Most_profitable_products"] = most_profit_pkr
        results["Most_profitable_products_USD"] = most_profit_pkr / EXCHANGE_RATE
        logger.info(f"Most profitable (PKR):\n{most_profit_pkr}")
        logger.info(f"Most profitable (USD):\n{results['Most_profitable_products_USD']}")

        # Least profitable
        least_profit_pkr = df.groupby("Product")["Profit"].sum().sort_values().head(5)
        results["Least_profitable_products"] = least_profit_pkr
        results["Least_profitable_products_USD"] = least_profit_pkr / EXCHANGE_RATE
        logger.info(f"Least profitable (PKR):\n{least_profit_pkr}")
        logger.info(f"Least profitable (USD):\n{results['Least_profitable_products_USD']}")

        results["Highest_Discount_Products"] = df.groupby("Product")["Discount"].mean().sort_values(ascending=False).head(10)
        results["Lowest_Discount_Products"] = df.groupby("Product")["Discount"].mean().sort_values().head(10)

        # Category wise
        cat_rev_pkr = df.groupby("Category")["Sales"].sum()
        cat_profit_pkr = df.groupby("Category")["Profit"].sum()
        results["Category_Wise_Revenue"] = cat_rev_pkr
        results["Category_Wise_Revenue_USD"] = cat_rev_pkr / EXCHANGE_RATE
        results["Category_Wise_Profit"] = cat_profit_pkr
        results["Category_Wise_Profit_USD"] = cat_profit_pkr / EXCHANGE_RATE
        results["Category_Wise_Return_Rate"] = df.groupby("Category")["Returned"].apply(lambda x: (x == "Yes").mean() * 100)

        logger.info(f"Category Revenue (PKR):\n{cat_rev_pkr}")
        logger.info(f"Category Revenue (USD):\n{results['Category_Wise_Revenue_USD']}")
        logger.info(f"Category Profit (PKR):\n{cat_profit_pkr}")
        logger.info(f"Category Profit (USD):\n{results['Category_Wise_Profit_USD']}")
        logger.info(f"Category Return Rate:\n{results['Category_Wise_Return_Rate']}")

        return results
    except Exception as e:
        logger.error(f"Product analysis failed: {e}", exc_info=True)
        raise


def customer_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n\n\n\n\n================== Customer Analysis =====================")
    results = {}
    try:
        # Top 20 customers
        top20_pkr = df.groupby(["Customer_ID", "Customer_Name"])["Sales"].sum().sort_values(ascending=False).head(20)
        results["top20_customers"] = top20_pkr
        results["top20_customers_USD"] = top20_pkr / EXCHANGE_RATE
        logger.info(f"Top 20 customers (PKR):\n{top20_pkr}")
        logger.info(f"Top 20 customers (USD):\n{results['top20_customers_USD']}")

        repeat = df.groupby("Customer_ID").size()
        results["repeat_customers"] = repeat[repeat > 1]
        logger.info(f"Repeat customers (count): {len(results['repeat_customers'])}")

        high_value_pkr = df.groupby("Customer_ID")["Sales"].sum().sort_values(ascending=False)
        results["High_value_customers"] = high_value_pkr
        results["High_value_customers_USD"] = high_value_pkr / EXCHANGE_RATE
        logger.info(f"High value customers (PKR):\n{high_value_pkr.head(10)}")
        logger.info(f"High value customers (USD):\n{results['High_value_customers_USD'].head(10)}")

        # Age group
        age_sales_sum_pkr = df.groupby("Age_Group")["Sales"].sum()
        age_sales_avg_pkr = df.groupby("Age_Group")["Sales"].mean()
        age_qty_sum = df.groupby("Age_Group")["Quantity"].sum()
        results["Age_group_sales_sum"] = age_sales_sum_pkr
        results["Age_group_sales_sum_USD"] = age_sales_sum_pkr / EXCHANGE_RATE
        results["Age_group_sales_avg"] = age_sales_avg_pkr
        results["Age_group_sales_avg_USD"] = age_sales_avg_pkr / EXCHANGE_RATE
        results["Age_group_qty_sum"] = age_qty_sum
        logger.info(f"Age group sales sum (PKR):\n{age_sales_sum_pkr}")
        logger.info(f"Age group sales sum (USD):\n{results['Age_group_sales_sum_USD']}")
        logger.info(f"Age group sales avg (PKR):\n{age_sales_avg_pkr}")
        logger.info(f"Age group sales avg (USD):\n{results['Age_group_sales_avg_USD']}")
        logger.info(f"Age group quantity sum:\n{age_qty_sum}")

        # Gender
        gender_sales_sum_pkr = df.groupby("Gender")["Sales"].sum()
        gender_sales_avg_pkr = df.groupby("Gender")["Sales"].mean()
        results["Gender_sales_sum"] = gender_sales_sum_pkr
        results["Gender_sales_sum_USD"] = gender_sales_sum_pkr / EXCHANGE_RATE
        results["Gender_sales_avg"] = gender_sales_avg_pkr
        results["Gender_sales_avg_USD"] = gender_sales_avg_pkr / EXCHANGE_RATE
        logger.info(f"Gender sales sum (PKR):\n{gender_sales_sum_pkr}")
        logger.info(f"Gender sales sum (USD):\n{results['Gender_sales_sum_USD']}")
        logger.info(f"Gender sales avg (PKR):\n{gender_sales_avg_pkr}")
        logger.info(f"Gender sales avg (USD):\n{results['Gender_sales_avg_USD']}")

        # Segmentation
        df["Customer_Segmentation"] = np.where(
            df["Sales"] >= rules["high_sales_limit"], "High_Sales",
            np.where(df["Sales"] >= rules["mid_sales_limit"], "Medium_Sales", "Low_Sales")
        )
        results["Customer_Segmentation"] = df["Customer_Segmentation"].value_counts()
        logger.info(f"Customer segments:\n{results['Customer_Segmentation']}")

        return results
    except Exception as e:
        logger.error(f"Customer analysis failed: {e}", exc_info=True)
        raise


def regional_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Regional Analysis ==========")
    results = {}
    try:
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

        country_pkr = df.groupby("Country").agg(agg_dict)
        city_pkr = df.groupby("City").agg(agg_dict)
        region_pkr = df.groupby("Region").agg(agg_dict)

        monetary_cols = ["Sales", "Profit", "Cost", "Unit_Price", "Shipping_Cost", "Discount"]

        def add_usd_agg(df_agg, suffix=""):
            df_usd = df_agg.copy()
            for col in monetary_cols:
                if col in df_agg.columns.get_level_values(0):
                    for func in df_agg.columns.get_level_values(1).unique():
                        if (col, func) in df_agg.columns:
                            df_usd[(col, func)] = df_agg[(col, func)] / EXCHANGE_RATE
            return df_usd

        results["Country_Wise"] = country_pkr
        results["Country_Wise_USD"] = add_usd_agg(country_pkr)
        results["City_Wise"] = city_pkr
        results["City_Wise_USD"] = add_usd_agg(city_pkr)
        results["Region_Wise"] = region_pkr
        results["Region_Wise_USD"] = add_usd_agg(region_pkr)

        logger.info("Country-wise summary (PKR):\n" + str(country_pkr.head()))
        logger.info("Country-wise summary (USD):\n" + str(results["Country_Wise_USD"].head()))

        city_sales_pkr = df.groupby("City")["Sales"].sum()
        region_sales_pkr = df.groupby("Region")["Sales"].sum()
        results["City_Sales"] = city_sales_pkr
        results["City_Sales_USD"] = city_sales_pkr / EXCHANGE_RATE
        results["Region_Sales"] = region_sales_pkr
        results["Region_Sales_USD"] = region_sales_pkr / EXCHANGE_RATE

        best_city = city_sales_pkr.idxmax()
        worst_city = city_sales_pkr.idxmin()
        best_region = region_sales_pkr.idxmax()
        worst_region = region_sales_pkr.idxmin()
        logger.info(f"Best city: {best_city} (sales: {city_sales_pkr.max():.2f} PKR / {city_sales_pkr.max()/EXCHANGE_RATE:.2f} USD)")
        logger.info(f"Worst city: {worst_city} (sales: {city_sales_pkr.min():.2f} PKR / {city_sales_pkr.min()/EXCHANGE_RATE:.2f} USD)")
        logger.info(f"Best region: {best_region} (sales: {region_sales_pkr.max():.2f} PKR / {region_sales_pkr.max()/EXCHANGE_RATE:.2f} USD)")
        logger.info(f"Worst region: {worst_region} (sales: {region_sales_pkr.min():.2f} PKR / {region_sales_pkr.min()/EXCHANGE_RATE:.2f} USD)")

        return results
    except Exception as e:
        logger.error(f"Regional analysis failed: {e}", exc_info=True)
        raise


def advanced_analysis(df: pd.DataFrame) -> dict:
    logger.info("\n========== Advanced Analysis ==========")
    results = {}
    try:
        monthly_sales_pkr = df.groupby("Month")["Sales"].sum()
        monthly_profit_pkr = df.groupby("Month")["Profit"].sum()
        quarterly_sales_pkr = df.groupby("Quarter")["Sales"].sum()
        yearly_sales_pkr = df.groupby("Year")["Sales"].sum()

        results["monthly_sales"] = monthly_sales_pkr
        results["monthly_sales_USD"] = monthly_sales_pkr / EXCHANGE_RATE
        results["monthly_profit"] = monthly_profit_pkr
        results["monthly_profit_USD"] = monthly_profit_pkr / EXCHANGE_RATE
        results["quarterly_sales"] = quarterly_sales_pkr
        results["quarterly_sales_USD"] = quarterly_sales_pkr / EXCHANGE_RATE
        results["yearly_sales"] = yearly_sales_pkr
        results["yearly_sales_USD"] = yearly_sales_pkr / EXCHANGE_RATE

        results["revenue_growth"] = monthly_sales_pkr.pct_change() * 100
        results["profit_growth"] = monthly_profit_pkr.pct_change() * 100

        logger.info(f"Monthly sales (PKR):\n{monthly_sales_pkr}")
        logger.info(f"Monthly sales (USD):\n{results['monthly_sales_USD']}")
        logger.info(f"Monthly profit (PKR):\n{monthly_profit_pkr}")
        logger.info(f"Monthly profit (USD):\n{results['monthly_profit_USD']}")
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
    except Exception as e:
        logger.error(f"Advanced analysis failed: {e}", exc_info=True)
        raise
# ------------------ VISUALIZATIONS (USD only) ------------------
def visualization(df: pd.DataFrame, product_res: dict, regional_res: dict,
                  advanced_res: dict, customer_res: dict, kpis: dict, save_folder: str):
    logger.info("\n========== Generating Visualizations (USD) ==========")
    os.makedirs(save_folder, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="viridis")
    sns.set_context("notebook", font_scale=1.2)
    plt.rcParams['figure.figsize'] = (12, 7)
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.titleweight'] = 'bold'

    def usd_format(x, pos):
        return f'${x:,.0f}'

    def to_usd(series_pkr):
        return series_pkr / EXCHANGE_RATE

    # 1. Top 10 Products (USD)
    plt.figure()
    top10_pkr = product_res["top10"]
    top10_usd = to_usd(top10_pkr).reset_index()
    top10_usd.columns = ["Product", "Sales_USD"]
    ax = sns.barplot(data=top10_usd, x="Sales_USD", y="Product", palette="Blues_r")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3)
    plt.title("Top 10 Products by Total Sales (USD)", fontweight='bold')
    plt.xlabel("Total Sales (USD)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}01_top_products.png", dpi=150)
    plt.close()

    # 2. Worst 10 Products (USD)
    plt.figure()
    worst10_pkr = product_res["worst10"]
    worst10_usd = to_usd(worst10_pkr).reset_index()
    worst10_usd.columns = ["Product", "Sales_USD"]
    ax = sns.barplot(data=worst10_usd, x="Sales_USD", y="Product", palette="Reds_r")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3)
    plt.title("Worst 10 Products by Total Sales (USD)", fontweight='bold')
    plt.xlabel("Total Sales (USD)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}02_worst_products.png", dpi=150)
    plt.close()

    # 3. Most Profitable Products (USD)
    plt.figure()
    prof_pkr = product_res["Most_profitable_products"]
    prof_usd = to_usd(prof_pkr).reset_index()
    prof_usd.columns = ["Product", "Profit_USD"]
    ax = sns.barplot(data=prof_usd, x="Profit_USD", y="Product", palette="Greens_r")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3)
    plt.title("Most Profitable Products (USD)", fontweight='bold')
    plt.xlabel("Profit (USD)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}03_most_profitable.png", dpi=150)
    plt.close()

    # 4. Least Profitable Products (USD)
    plt.figure()
    least_pkr = product_res["Least_profitable_products"]
    least_usd = to_usd(least_pkr).reset_index()
    least_usd.columns = ["Product", "Profit_USD"]
    ax = sns.barplot(data=least_usd, x="Profit_USD", y="Product", palette="Oranges_r")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3)
    plt.title("Least Profitable Products (USD)", fontweight='bold')
    plt.xlabel("Profit (USD)")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{save_folder}04_least_profitable.png", dpi=150)
    plt.close()

    # 5. City-wise Sales (USD)
    plt.figure()
    city_pkr = regional_res["City_Sales"]
    city_usd = to_usd(city_pkr).reset_index()
    city_usd.columns = ["City", "Sales_USD"]
    ax = sns.barplot(data=city_usd, x="Sales_USD", y="City", palette="Set2")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3)
    plt.title("City-wise Sales Performance (USD)", fontweight='bold')
    plt.xlabel("Total Sales (USD)")
    plt.ylabel("City")
    plt.tight_layout()
    plt.savefig(f"{save_folder}05_city_sales.png", dpi=150)
    plt.close()

    # 6. Region-wise Sales (USD)
    plt.figure()
    region_pkr = regional_res["Region_Sales"]
    region_usd = to_usd(region_pkr).reset_index()
    region_usd.columns = ["Region", "Sales_USD"]
    ax = sns.barplot(data=region_usd, x="Sales_USD", y="Region", palette="Set3")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3)
    plt.title("Region-wise Sales Performance (USD)", fontweight='bold')
    plt.xlabel("Total Sales (USD)")
    plt.ylabel("Region")
    plt.tight_layout()
    plt.savefig(f"{save_folder}06_region_sales.png", dpi=150)
    plt.close()

    # 7. Monthly Sales Trend (USD)
    monthly_pkr = df.groupby(df["Order_Date"].dt.month)["Sales"].sum()
    monthly_usd = to_usd(monthly_pkr).reset_index()
    monthly_usd.columns = ["Month", "Sales_USD"]
    plt.figure()
    ax = sns.lineplot(data=monthly_usd, x="Month", y="Sales_USD", marker="o", color="steelblue", linewidth=2.5)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    plt.title("Monthly Sales Trend (USD)", fontweight='bold')
    plt.xlabel("Month")
    plt.ylabel("Total Sales (USD)")
    plt.xticks(range(1, 13))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_folder}07_monthly_trend.png", dpi=150)
    plt.close()

    # 8. Monthly Profit (USD)
    monthly_profit_pkr = advanced_res["monthly_profit"]
    monthly_profit_usd = to_usd(monthly_profit_pkr).reset_index()
    monthly_profit_usd.columns = ["Month", "Profit_USD"]
    plt.figure()
    ax = sns.barplot(data=monthly_profit_usd, x="Month", y="Profit_USD", palette="Blues_d")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(usd_format))
    ax.bar_label(ax.containers[0], fmt='$%d', padding=3, rotation=90)
    plt.title("Monthly Profit (USD)", fontweight='bold')
    plt.xlabel("Month")
    plt.ylabel("Profit (USD)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{save_folder}08_monthly_profit.png", dpi=150)
    plt.close()

    # 9. Profit Margin by Region (boxplot)
    plt.figure()
    sns.boxplot(data=df, x="Region", y="Profit_Margin", palette="Set3")
    plt.title("Profit Margin Distribution by Region", fontweight='bold')
    plt.xlabel("Region")
    plt.ylabel("Profit Margin (%)")
    plt.tight_layout()
    plt.savefig(f"{save_folder}09_profit_margin_region.png", dpi=150)
    plt.close()

    # 10. Customer Segmentation Pie
    seg_counts = customer_res["Customer_Segmentation"]
    plt.figure(figsize=(8, 8))
    colors = sns.color_palette("pastel")
    plt.pie(seg_counts.values, labels=seg_counts.index, autopct="%1.1f%%",
            startangle=140, colors=colors, textprops={'fontsize': 12})
    plt.title("Customer Segmentation", fontweight='bold', fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{save_folder}10_customer_segments.png", dpi=150)
    plt.close()

    # 11. Correlation Heatmap
    corr = advanced_res["correlation"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
    plt.title("Feature Correlation Heatmap", fontweight='bold', fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{save_folder}11_correlation_heatmap.png", dpi=150)
    plt.close()

    # 12. KPI Summary Card (both PKR and USD)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Key Business Metrics (PKR & USD)", fontsize=18, fontweight='bold')

    metrics = [
        ("Total Sales", kpis["Total_Revenue_PKR"], kpis["Total_Revenue_USD"]),
        ("Total Profit", kpis["Total_Profit_PKR"], kpis["Total_Profit_USD"]),
        ("Avg Order Value", kpis["Average_Order_Value_PKR"], kpis["Average_Order_Value_USD"])
    ]

    for i, (label, pkr_val, usd_val) in enumerate(metrics):
        axs[i].bar(["PKR", "USD"], [pkr_val, usd_val], color=['#ff7f0e', '#1f77b4'])
        axs[i].set_title(label, fontweight='bold')
        axs[i].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, p: f'{x:,.0f}'))
        for j, v in enumerate([pkr_val, usd_val]):
            axs[i].text(j, v + 0.05 * max(pkr_val, usd_val), f'{v:,.0f}', ha='center', fontweight='bold')
        axs[i].grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(f"{save_folder}12_kpi_summary.png", dpi=150)
    plt.close()

    logger.info(f"All charts (in USD) saved to {save_folder}")

# ------------------ EXPORT REPORTS (both currencies) ------------------
def export_reports(df: pd.DataFrame, kpis: dict, product_res: dict, regional_res: dict,
                   advanced_res: dict, customer_res: dict, excel_path: str, csv_path: str):
    logger.info("\n========== Exporting Reports ==========")
    os.makedirs(os.path.dirname(excel_path), exist_ok=True)

    # KPI DataFrame with both currencies
    kpi_data = {
        "Metric": [
            "Total Sales (PKR)", "Total Sales (USD)",
            "Total Profit (PKR)", "Total Profit (USD)",
            "Average Sales (PKR)", "Average Sales (USD)",
            "Average Profit (PKR)", "Average Profit (USD)",
            "Average Customer Spend (PKR)", "Average Customer Spend (USD)",
            "Average Order Value (PKR)", "Average Order Value (USD)",
            "Total Orders", "Overall Profit Margin %",
            "Average Delivery Time (days)", "Total Delivery Days",
            "Average Customer Rating", "Sum of Customer Rating"
        ],
        "Value": [
            kpis["Total_Revenue_PKR"], kpis["Total_Revenue_USD"],
            kpis["Total_Profit_PKR"], kpis["Total_Profit_USD"],
            kpis["Average_Revenue_PKR"], kpis["Average_Revenue_USD"],
            kpis["Average_Profit_PKR"], kpis["Average_Profit_USD"],
            kpis["Average_Customer_Spend_PKR"], kpis["Average_Customer_Spend_USD"],
            kpis["Average_Order_Value_PKR"], kpis["Average_Order_Value_USD"],
            kpis["Total_Orders"], kpis["Overall_Profit_Margin"],
            kpis["Average_Delivery_Time"], kpis["All_Days_Delivery_Time"],
            kpis["Average_Customer_Rating"], kpis["Sum_Customer_Rating"]
        ]
    }
    kpi_df = pd.DataFrame(kpi_data)
    kpi_df["Value"] = kpi_df["Value"].round(2)

    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
            kpi_df.to_excel(writer, sheet_name="Business_KPIs", index=False)

            # Helper to write a Series with both PKR and USD columns
            def write_series(series_pkr, sheet_name, value_name, index_name="Index", usd_series=None):
                if usd_series is None:
                    usd_series = series_pkr / EXCHANGE_RATE
                df_out = pd.DataFrame({
                    index_name: series_pkr.index,
                    f"{value_name}_PKR": series_pkr.values,
                    f"{value_name}_USD": usd_series.values
                })
                df_out.to_excel(writer, sheet_name=sheet_name, index=False)

            # Product sheets
            write_series(product_res["top10"], "Top_10_Products", "Sales", "Product", product_res["top10_USD"])
            write_series(product_res["worst10"], "Worst_10_Products", "Sales", "Product", product_res["worst10_USD"])
            write_series(product_res["Most_profitable_products"], "Most_Profitable", "Profit", "Product", product_res["Most_profitable_products_USD"])
            write_series(product_res["Least_profitable_products"], "Least_Profitable", "Profit", "Product", product_res["Least_profitable_products_USD"])
            write_series(product_res["Category_Wise_Revenue"], "Category_Revenue", "Revenue", "Category", product_res["Category_Wise_Revenue_USD"])
            write_series(product_res["Category_Wise_Profit"], "Category_Profit", "Profit", "Category", product_res["Category_Wise_Profit_USD"])
            product_res["Category_Wise_Return_Rate"].to_excel(writer, sheet_name="Category_Return_Rate")  # non-monetary

            # Regional sheets (with multi-index columns)
            regional_res["Region_Wise"].to_excel(writer, sheet_name="Region_Analysis_PKR")
            regional_res["Region_Wise_USD"].to_excel(writer, sheet_name="Region_Analysis_USD")
            regional_res["City_Wise"].to_excel(writer, sheet_name="City_Analysis_PKR")
            regional_res["City_Wise_USD"].to_excel(writer, sheet_name="City_Analysis_USD")
            write_series(regional_res["City_Sales"], "City_Sales", "Sales", "City", regional_res["City_Sales_USD"])
            write_series(regional_res["Region_Sales"], "Region_Sales", "Sales", "Region", regional_res["Region_Sales_USD"])

            # Advanced sheets
            write_series(advanced_res["monthly_sales"], "Monthly_Sales", "Sales", "Month", advanced_res["monthly_sales_USD"])
            write_series(advanced_res["monthly_profit"], "Monthly_Profit", "Profit", "Month", advanced_res["monthly_profit_USD"])
            write_series(advanced_res["quarterly_sales"], "Quarterly_Sales", "Sales", "Quarter", advanced_res["quarterly_sales_USD"])
            write_series(advanced_res["yearly_sales"], "Yearly_Sales", "Sales", "Year", advanced_res["yearly_sales_USD"])
            advanced_res["profit_growth"].to_excel(writer, sheet_name="Profit_Growth")
            advanced_res["correlation"].to_excel(writer, sheet_name="Correlation_Matrix")

            # Customer sheets
            write_series(customer_res["top20_customers"], "Top_20_Customers", "Sales", "Customer", customer_res["top20_customers_USD"])
            write_series(customer_res["High_value_customers"], "High_Value_Customers", "Sales", "Customer_ID", customer_res["High_value_customers_USD"])
            write_series(customer_res["Age_group_sales_sum"], "Age_Group_Sales_Sum", "Sales", "Age_Group", customer_res["Age_group_sales_sum_USD"])
            write_series(customer_res["Age_group_sales_avg"], "Age_Group_Sales_Avg", "Sales", "Age_Group", customer_res["Age_group_sales_avg_USD"])
            write_series(customer_res["Gender_sales_sum"], "Gender_Sales_Sum", "Sales", "Gender", customer_res["Gender_sales_sum_USD"])
            write_series(customer_res["Gender_sales_avg"], "Gender_Sales_Avg", "Sales", "Gender", customer_res["Gender_sales_avg_USD"])
            customer_res["Customer_Segmentation"].to_excel(writer, sheet_name="Customer_Segments")

        logger.info(f"Excel report saved: {excel_path}")

        df.to_csv(csv_path, index=False)
        logger.info(f"CSV saved: {csv_path}")

    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise

# ------------------ MAIN PIPELINE ------------------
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
                      customer_res, kpis, rules["charts_folder"])

        export_reports(df, kpis, product_res, regional_res, advanced_res,
                       customer_res, rules["output_FileExcel"], rules["Output_csvFile"])

        logger.info("=== Pipeline completed successfully ===")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()