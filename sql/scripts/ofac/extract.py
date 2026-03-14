"""Extract OFAC-sanctioned Ethereum addresses from SDN XML.

Parses the US Treasury OFAC SDN_ENHANCED.XML file and extracts all
Ethereum wallet addresses. Uses streaming iterparse for memory
efficiency on the ~105 MB XML file.

Usage:
    python scripts/ofac/extract.py \
        --xml_path /path/to/SDN_ENHANCED.XML \
        --output_csv data/ofac_eth_addresses.csv
"""

import argparse
import logging
import re
import xml.etree.ElementTree as ET

import pandas as pd

logger = logging.getLogger(__name__)

ETH_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")


def _strip_ns(tag):
    """Remove XML namespace prefix from tag name."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def extract_eth_addresses(xml_path):
    """Parse SDN_ENHANCED.XML and return DataFrame of sanctioned ETH addresses.

    Args:
        xml_path: Path to the OFAC SDN_ENHANCED.XML file.

    Returns:
        DataFrame with columns: address, address_raw, is_primary, source.
        Deduplicated by lowercase address.
    """
    eth_addresses = []
    context = ET.iterparse(xml_path, events=("end",))

    for _event, elem in context:
        if _strip_ns(elem.tag) != "feature":
            continue

        type_text = None
        value_text = None
        is_primary = None

        for child in elem:
            name = _strip_ns(child.tag)
            if name == "type" and child.text:
                type_text = child.text.strip()
            elif name == "value" and child.text:
                value_text = child.text.strip()
            elif name == "isPrimary" and child.text:
                is_primary = child.text.strip().lower() == "true"

        if (
            type_text is not None
            and value_text is not None
            and "Digital Currency Address" in type_text
            and "ETH" in type_text
            and ETH_RE.match(value_text)
        ):
            eth_addresses.append({
                "address": value_text.lower(),
                "address_raw": value_text,
                "is_primary": is_primary,
                "source": "OFAC_SDN",
            })

        elem.clear()

    df = pd.DataFrame(eth_addresses).drop_duplicates(subset=["address"])
    logger.info("Extracted %d unique Ethereum OFAC addresses", len(df))
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Extract OFAC-sanctioned Ethereum addresses from SDN XML"
    )
    parser.add_argument(
        "--xml_path", required=True,
        help="Path to SDN_ENHANCED.XML file",
    )
    parser.add_argument(
        "--output_csv", default="data/ofac_eth_addresses.csv",
        help="Output CSV path (default: data/ofac_eth_addresses.csv)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df = extract_eth_addresses(args.xml_path)
    df.to_csv(args.output_csv, index=False)
    logger.info("Saved to %s", args.output_csv)


if __name__ == "__main__":
    main()
