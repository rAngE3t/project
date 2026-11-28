
import json

from services.api_client import fetch_crypto_data
from services.json_processor import process_crypto_data
from services.gemini_service import enrich_crypto_data


def main():

    print("================================")
    print(" CRYPTO AI MONITORING SYSTEM")
    print("================================")

    try:

        # STEP 1: Fetch API data
        print("\nStep 1: Fetching crypto data...")

        raw_data = fetch_crypto_data()

        print("API data fetched successfully!")

        # STEP 2: Process JSON
        print("\nStep 2: Processing JSON...")

        processed_data = process_crypto_data(raw_data)

        print(
            "Processed records:",
            len(processed_data)
        )

        # STEP 3: Gemini AI enrichment
        print("\nStep 3: Enriching JSON using Gemini...")

        enriched_data = enrich_crypto_data(processed_data)

        # STEP 4: Display enriched JSON
        print("\nStep 4: Final enriched JSON")

        print(
            json.dumps(
                enriched_data,
                indent=4
            )
        )

        # STEP 5: Save enriched JSON locally
        with open(
            "enriched_crypto.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                enriched_data,
                file,
                indent=4
            )

        print("\nEnriched JSON saved successfully!")

        successful = sum(
            1 for coin in enriched_data
            if coin.get("ai_analysis") is not None
        )

        print("\n================================")
        print("TOTAL RECORDS:", len(enriched_data))
        print("AI ANALYZED:", successful)
        print("AI FAILED:", len(enriched_data) - successful)
        print("================================")

    except Exception as error:

        print("\nApplication Error:", error)


if __name__ == "__main__":
    main()
