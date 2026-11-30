# ============================================================
# KHETRAKSHAK AI
# 38-CLASS CROP-AWARE DISEASE KNOWLEDGE BASE
# ============================================================

import re


def _normalize_key(value: str) -> str:
    """Normalize crop/disease labels to lowercase snake_case for reliable lookup."""
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _strip_crop_prefix(crop_key: str, disease_key: str) -> str:
    """Handle predictors that emit either 'Early_blight' or 'Tomato_Early_blight'."""
    for prefix in (f"{crop_key}_", f"{crop_key}_{crop_key}_"):
        if disease_key.startswith(prefix):
            return disease_key[len(prefix):]
    return disease_key


# Map PlantVillage crop variants to canonical keys
CROP_ALIASES = {
    "apple": "apple",
    "blueberry": "blueberry",
    "cherry": "cherry",
    "cherry_including_sour": "cherry",
    "corn": "corn",
    "corn_maize": "corn",
    "maize": "corn",
    "grape": "grape",
    "orange": "orange",
    "peach": "peach",
    "pepper": "pepper_bell",
    "pepper_bell": "pepper_bell",
    "bell_pepper": "pepper_bell",
    "potato": "potato",
    "raspberry": "raspberry",
    "soybean": "soybean",
    "squash": "squash",
    "strawberry": "strawberry",
    "tomato": "tomato",
}

DISEASE_DATABASE = {
    "apple": {
        "apple_scab": {
            "severity": "Medium",
            "symptoms": "Olive or dark lesions that may enlarge and become scabby.",
            "recommendations": [
                "Remove heavily affected leaves and plant debris.",
                "Improve air circulation around the plant.",
                "Avoid prolonged leaf wetness.",
                "Use locally approved disease-management products according to their labels.",
            ],
            "prevention": [
                "Maintain good orchard sanitation.",
                "Remove fallen infected leaves.",
                "Monitor new foliage regularly.",
            ],
        },
        "black_rot": {
            "severity": "High",
            "symptoms": "Dark lesions and progressive tissue damage on leaves and fruit.",
            "recommendations": [
                "Remove severely infected plant material.",
                "Remove diseased debris from around the plant.",
                "Improve canopy ventilation.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Maintain orchard sanitation.",
                "Remove mummified fruit and infected debris.",
                "Inspect plants regularly.",
            ],
        },
        "cedar_apple_rust": {
            "severity": "Medium",
            "symptoms": "Yellow-orange leaf spots that may develop distinctive rust-like structures.",
            "recommendations": [
                "Remove severely affected foliage where practical.",
                "Improve airflow around the canopy.",
                "Monitor new growth for additional symptoms.",
                "Follow local agricultural disease-management guidance.",
            ],
            "prevention": [
                "Maintain good orchard sanitation.",
                "Monitor susceptible plants during favorable disease conditions.",
            ],
        },
    },
    "cherry": {
        "powdery_mildew": {
            "severity": "Medium",
            "symptoms": "White powder-like growth appearing on leaf surfaces and young plant tissue.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Improve air circulation.",
                "Avoid excessive humidity around foliage.",
                "Use locally approved disease-management products according to their labels.",
            ],
            "prevention": [
                "Maintain adequate spacing.",
                "Avoid excessive nitrogen fertilization.",
                "Inspect young leaves regularly.",
            ],
        },
    },
    "corn": {
        "cercospora_leaf_spot_gray_leaf_spot": {
            "severity": "Medium",
            "symptoms": "Gray or brown elongated lesions developing on corn leaves.",
            "recommendations": [
                "Remove or manage infected crop residue where appropriate.",
                "Improve field airflow where possible.",
                "Monitor disease progression.",
                "Follow local agricultural disease-management guidance.",
            ],
            "prevention": [
                "Practice crop rotation.",
                "Manage crop residue.",
                "Use healthy planting material.",
            ],
        },
        "common_rust": {
            "severity": "Medium",
            "symptoms": "Small reddish-brown rust-colored pustules appearing on leaves.",
            "recommendations": [
                "Monitor disease progression across the field.",
                "Maintain proper crop nutrition.",
                "Follow locally recommended disease-management practices.",
            ],
            "prevention": [
                "Use suitable resistant varieties where available.",
                "Maintain good field management.",
            ],
        },
        "northern_leaf_blight": {
            "severity": "High",
            "symptoms": "Large elongated gray-green to brown lesions on corn leaves.",
            "recommendations": [
                "Monitor affected plants closely.",
                "Manage infected crop residue.",
                "Improve field sanitation.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Practice crop rotation.",
                "Use resistant varieties where available.",
                "Manage crop residue.",
            ],
        },
    },
    "grape": {
        "black_rot": {
            "severity": "High",
            "symptoms": "Dark lesions and progressive tissue damage on grape leaves and fruit.",
            "recommendations": [
                "Remove severely infected plant material.",
                "Remove diseased debris from around the vine.",
                "Improve canopy ventilation.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Maintain vineyard sanitation.",
                "Remove mummified fruit and infected debris.",
                "Inspect vines regularly.",
            ],
        },
        "esca_black_measles": {
            "severity": "High",
            "symptoms": "Leaf discoloration and characteristic spotting associated with grapevine decline.",
            "recommendations": [
                "Remove severely affected plant material where appropriate.",
                "Monitor the vine for progressive decline.",
                "Maintain vineyard sanitation.",
                "Consult a local plant-health specialist for severe cases.",
            ],
            "prevention": [
                "Use healthy planting material.",
                "Maintain pruning and sanitation practices.",
                "Inspect vines regularly.",
            ],
        },
        "leaf_blight_isariopsis_leaf_spot": {
            "severity": "Medium",
            "symptoms": "Dark leaf spots that may expand and cause affected tissue to deteriorate.",
            "recommendations": [
                "Remove severely affected leaves where practical.",
                "Improve canopy ventilation.",
                "Avoid prolonged leaf wetness.",
                "Follow local disease-management guidance.",
            ],
            "prevention": [
                "Maintain vineyard sanitation.",
                "Improve canopy airflow.",
                "Monitor foliage regularly.",
            ],
        },
    },
    "orange": {
        "haunglongbing_citrus_greening": {
            "severity": "High",
            "symptoms": "Leaf yellowing and uneven chlorosis associated with citrus greening.",
            "recommendations": [
                "Inspect the plant and surrounding citrus trees.",
                "Consult an agricultural or plant-health specialist for confirmation.",
                "Manage insect vectors according to local agricultural guidance.",
                "Remove affected plants when officially recommended.",
            ],
            "prevention": [
                "Use certified healthy planting material.",
                "Monitor for insect vectors.",
                "Regularly inspect citrus trees.",
            ],
        },
    },
    "peach": {
        "bacterial_spot": {
            "severity": "Medium",
            "symptoms": "Small dark lesions that may enlarge and cause tissue damage.",
            "recommendations": [
                "Remove severely affected plant material where practical.",
                "Avoid unnecessary leaf wetness.",
                "Improve air circulation.",
                "Follow locally approved bacterial-disease management guidance.",
            ],
            "prevention": [
                "Use healthy planting material.",
                "Maintain good orchard sanitation.",
                "Monitor new growth.",
            ],
        },
    },
    "pepper_bell": {
        "bacterial_spot": {
            "severity": "Medium",
            "symptoms": "Small water-soaked or dark lesions appearing on leaves and plant tissue.",
            "recommendations": [
                "Remove severely affected plant material.",
                "Avoid overhead irrigation.",
                "Maintain good field sanitation.",
                "Follow local agricultural recommendations.",
            ],
            "prevention": [
                "Use disease-free seed and planting material.",
                "Avoid working with wet plants.",
                "Practice crop rotation.",
            ],
        },
    },
    "potato": {
        "early_blight": {
            "severity": "Medium",
            "symptoms": "Dark circular leaf lesions, often with concentric ring patterns.",
            "recommendations": [
                "Remove severely affected foliage where practical.",
                "Manage crop debris.",
                "Avoid prolonged leaf wetness.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Practice crop rotation.",
                "Use healthy planting material.",
                "Maintain field sanitation.",
            ],
        },
        "late_blight": {
            "severity": "High",
            "symptoms": "Dark irregular lesions that can rapidly expand under favorable conditions.",
            "recommendations": [
                "Inspect surrounding plants immediately.",
                "Remove severely infected plant material where appropriate.",
                "Avoid overhead irrigation and prolonged leaf wetness.",
                "Seek local agricultural guidance for appropriate disease-management products.",
            ],
            "prevention": [
                "Use healthy planting material.",
                "Monitor fields frequently during favorable weather.",
                "Maintain good field sanitation.",
            ],
        },
    },
    "squash": {
        "powdery_mildew": {
            "severity": "Medium",
            "symptoms": "White powder-like fungal growth covering portions of leaf surfaces.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Improve air circulation.",
                "Avoid excessive humidity around foliage.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Provide adequate plant spacing.",
                "Avoid excessive nitrogen.",
                "Monitor leaves regularly.",
            ],
        },
    },
    "strawberry": {
        "leaf_scorch": {
            "severity": "Medium",
            "symptoms": "Dark reddish-purple spots that may expand and cause leaf tissue to appear scorched.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Maintain field sanitation.",
                "Avoid prolonged leaf wetness.",
                "Follow local agricultural disease-management guidance.",
            ],
            "prevention": [
                "Remove infected plant debris.",
                "Maintain good airflow.",
                "Monitor plants regularly.",
            ],
        },
    },
    "tomato": {
        "bacterial_spot": {
            "severity": "Medium",
            "symptoms": "Small dark lesions on leaves and other plant tissues.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Avoid overhead irrigation.",
                "Maintain field sanitation.",
                "Use locally approved management practices.",
            ],
            "prevention": [
                "Use disease-free seed.",
                "Avoid working with wet plants.",
                "Practice crop rotation.",
            ],
        },
        "early_blight": {
            "severity": "Medium",
            "symptoms": "Dark lesions with concentric rings, often beginning on older leaves.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Improve air circulation.",
                "Avoid prolonged leaf wetness.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Remove infected crop debris.",
                "Practice crop rotation.",
                "Maintain proper plant spacing.",
            ],
        },
        "late_blight": {
            "severity": "High",
            "symptoms": "Dark irregular lesions that can spread rapidly through foliage.",
            "recommendations": [
                "Inspect surrounding plants immediately.",
                "Remove severely infected plant material.",
                "Avoid prolonged leaf wetness.",
                "Seek local agricultural guidance for disease management.",
            ],
            "prevention": [
                "Use healthy planting material.",
                "Monitor plants frequently.",
                "Maintain good field sanitation.",
            ],
        },
        "leaf_mold": {
            "severity": "Medium",
            "symptoms": "Yellowish leaf areas with mold-like growth, particularly under humid conditions.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Improve greenhouse or field ventilation.",
                "Reduce excessive humidity.",
                "Follow locally approved disease-management guidance.",
            ],
            "prevention": [
                "Improve airflow.",
                "Avoid excessive humidity.",
                "Inspect lower leaf surfaces regularly.",
            ],
        },
        "septoria_leaf_spot": {
            "severity": "Medium",
            "symptoms": "Numerous small circular leaf spots that may contain darker centers.",
            "recommendations": [
                "Remove affected leaves where practical.",
                "Remove infected plant debris.",
                "Avoid overhead irrigation.",
                "Follow local disease-management guidance.",
            ],
            "prevention": [
                "Maintain field sanitation.",
                "Practice crop rotation.",
                "Avoid prolonged foliage wetness.",
            ],
        },
        "spider_mites": {
            "severity": "Medium",
            "symptoms": "Fine stippling, yellowing and possible webbing associated with spider mite activity.",
            "recommendations": [
                "Inspect the underside of leaves carefully.",
                "Monitor mite populations.",
                "Maintain adequate plant hydration.",
                "Use locally approved pest-management measures when necessary.",
            ],
            "prevention": [
                "Regularly inspect leaves.",
                "Avoid unnecessary broad-spectrum pesticide use.",
                "Encourage beneficial predatory organisms where appropriate.",
            ],
        },
        "spider_mites_two_spotted_spider_mite": {
            "severity": "Medium",
            "symptoms": "Fine stippling, yellowing and possible webbing associated with spider mite activity.",
            "recommendations": [
                "Inspect the underside of leaves carefully.",
                "Monitor mite populations.",
                "Maintain adequate plant hydration.",
                "Use locally approved pest-management measures when necessary.",
            ],
            "prevention": [
                "Regularly inspect leaves.",
                "Avoid unnecessary broad-spectrum pesticide use.",
                "Encourage beneficial predatory organisms where appropriate.",
            ],
        },
        "target_spot": {
            "severity": "Medium",
            "symptoms": "Circular brown lesions that may develop concentric target-like patterns.",
            "recommendations": [
                "Remove severely affected leaves.",
                "Improve airflow around plants.",
                "Avoid prolonged leaf wetness.",
                "Follow local disease-management guidance.",
            ],
            "prevention": [
                "Maintain adequate spacing.",
                "Remove infected debris.",
                "Practice crop rotation.",
            ],
        },
        "yellow_leaf_curl_virus": {
            "severity": "High",
            "symptoms": "Leaf curling, yellowing and reduced plant growth associated with viral infection.",
            "recommendations": [
                "Inspect plants for whitefly vectors.",
                "Remove severely affected plants when appropriate.",
                "Control insect vectors according to local agricultural guidance.",
                "Consult a plant-health specialist for confirmation.",
            ],
            "prevention": [
                "Use healthy planting material.",
                "Monitor and manage whitefly populations.",
                "Remove infected plants where recommended.",
            ],
        },
        "mosaic_virus": {
            "severity": "High",
            "symptoms": "Mosaic-like light and dark green patterns with possible leaf distortion.",
            "recommendations": [
                "Remove severely infected plants where appropriate.",
                "Avoid handling healthy plants after infected plants without sanitation.",
                "Disinfect tools regularly.",
                "Consult local agricultural guidance.",
            ],
            "prevention": [
                "Use healthy seed and planting material.",
                "Maintain tool hygiene.",
                "Control spread through careful handling.",
            ],
        },
    },
}


def get_treatment(crop: str, disease: str) -> dict:
    crop_norm = _normalize_key(crop)
    crop_key = CROP_ALIASES.get(crop_norm, crop_norm)
    disease_norm = _normalize_key(disease)

    if disease_norm in {"healthy", "healthy_leaf", "healthy_plant"}:
        return {
            "severity": "Low",
            "symptoms": "No disease pattern detected.",
            "recommendations": [
                "No disease treatment is required.",
                "Continue regular crop monitoring.",
                "Maintain appropriate irrigation and nutrition.",
            ],
            "prevention": [
                "Inspect plants regularly.",
                "Maintain good field hygiene.",
                "Use healthy planting material.",
            ],
        }

    crop_diseases = DISEASE_DATABASE.get(crop_key, {})
    disease_key = _strip_crop_prefix(crop_key, disease_norm)

    result = crop_diseases.get(disease_key) or crop_diseases.get(disease_norm)
    if result is None:
        return {
            "severity": "Unknown",
            "symptoms": "Disease information is not available in the current knowledge base.",
            "recommendations": [
                "Monitor the affected plant closely.",
                "Consult a local agricultural expert for confirmation.",
            ],
            "prevention": [
                "Maintain good field hygiene.",
                "Regularly inspect affected plants.",
            ],
        }

    return result