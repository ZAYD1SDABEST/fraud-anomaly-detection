from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException
from bs4 import BeautifulSoup
import time

# Configure Chrome options
options = Options()
options.page_load_strategy = 'normal'
options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

# Set up WebDriver
driver = webdriver.Chrome(options=options)

try:
    # Navigate to the Mercari search page
    driver.get("https://www.mercari.com/search/?categoryIds=2145-778-769&itemConditions=2-1&itemStatuses=1")
    print(f"Page title: {driver.title}")

    # Scroll to load dynamic content
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(5)  # Allow time for additional content to load

    # Wait for products to load
    try:
        WebDriverWait(driver, 30).until(
            EC.presence_of_all_elements_located((By.CSS_SELECTOR, "a[data-testid='ProductThumbWrapper']"))
        )
        print("Products loaded successfully.")
    except TimeoutException:
        print("Products did not load within the wait time.")
        print("Page source for debugging:")
        print(driver.page_source[:1000])  # Print the first 1000 characters
        driver.quit()
        exit()

    # Scrape product data using BeautifulSoup
    html_content = driver.page_source
    soup = BeautifulSoup(html_content, "html.parser")
    products = soup.find_all("a", {"data-testid": "ProductThumbWrapper"})

    # Display product details
    if products:
        print(f"Found {len(products)} products:")
        for product in products:
            print(f"Product link: {product.get('href')}")
            print(f"Product title: {product.text.strip()}")
    else:
        print("No products found.")

finally:
    driver.quit()


