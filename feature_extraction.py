# feature_extraction.py
import ipaddress
from urllib.parse import urlparse

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "is.gd", "ow.ly", "buff.ly",
    "cutt.ly", "rb.gy", "tiny.cc", "soo.gd"
}

def normalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url

def get_host(url: str) -> str:
    try:
        return (urlparse(normalize_url(url)).hostname or "").lower()
    except Exception:
        return ""

def is_ip_host(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False

def is_ip_url(url: str) -> bool:
    return is_ip_host(get_host(url))

def has_at_symbol(url: str) -> bool:
    return "@" in (url or "")

def is_shortener(url: str) -> bool:
    return get_host(url) in SHORTENERS


def extract_features(url: str, columns: list[str]) -> list[int]:
    """
    Returns features in the EXACT order of 'columns' from training.
    Values follow dataset style: 1 (legit), 0 (suspicious), -1 (phishing).
    """
    url_norm = normalize_url(url)
    parsed = urlparse(url_norm)

    host = (parsed.hostname or "").lower()
    full = url_norm
    after_proto = full.split("://", 1)[-1]

    feats = {}

    # 1) having_IPhaving_IP_Address
    feats["having_IPhaving_IP_Address"] = -1 if is_ip_host(host) else 1

    # 2) URLURL_Length
    L = len(full)
    if L < 54:
        feats["URLURL_Length"] = 1
    elif L <= 75:
        feats["URLURL_Length"] = 0
    else:
        feats["URLURL_Length"] = -1

    # 3) Shortining_Service
    feats["Shortining_Service"] = -1 if host in SHORTENERS else 1

    # 4) having_At_Symbol
    feats["having_At_Symbol"] = -1 if "@" in full else 1

    # 5) double_slash_redirecting (after protocol)
    feats["double_slash_redirecting"] = -1 if "//" in after_proto else 1

    # 6) Prefix_Suffix (hyphen in domain)
    feats["Prefix_Suffix"] = -1 if "-" in host else 1

    # 7) having_Sub_Domain
    if is_ip_host(host):
        feats["having_Sub_Domain"] = 1
    else:
        dot_count = host.count(".")
        if dot_count <= 1:
            feats["having_Sub_Domain"] = 1
        elif dot_count == 2:
            feats["having_Sub_Domain"] = 0
        else:
            feats["having_Sub_Domain"] = -1

    # 8) SSLfinal_State
    feats["SSLfinal_State"] = 1 if parsed.scheme == "https" else -1

    # 9) Domain_registeration_length (not implemented yet)
    feats["Domain_registeration_length"] = 0

    # 10) Favicon (not implemented yet)
    feats["Favicon"] = 0

    # 11) port
    if parsed.port is None:
        feats["port"] = 1
    else:
        if (parsed.scheme == "http" and parsed.port == 80) or (parsed.scheme == "https" and parsed.port == 443):
            feats["port"] = 1
        else:
            feats["port"] = -1

    # 12) HTTPS_token
    feats["HTTPS_token"] = -1 if ("https" in after_proto.lower() and parsed.scheme != "https") else 1

    # HTML/content based features (keep 0 for now)
    html_based = [
        "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
        "Submitting_to_email", "Abnormal_URL", "Redirect",
        "on_mouseover", "RightClick", "popUpWidnow", "Iframe"
    ]
    for k in html_based:
        feats[k] = 0

    # External/network based features (keep 0 for now)
    external = [
        "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
        "Google_Index", "Links_pointing_to_page", "Statistical_report"
    ]
    for k in external:
        feats[k] = 0

    # Output in training column order
    out = []
    for col in columns:
        col_clean = col.strip()
        out.append(int(feats.get(col_clean, 0)))
    return out