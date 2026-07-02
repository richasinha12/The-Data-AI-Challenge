"""
Generate realistic 100,000 candidate profiles for testing the ranker.
Produces a .jsonl file with varied candidate quality distribution.
"""

import json
import random
import os

random.seed(42)

FIRST_NAMES = [
    "Arjun", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Rohan",
    "Kavya", "Aditya", "Nisha", "Karan", "Pooja", "Siddharth", "Meera",
    "Akash", "Divya", "Nikhil", "Shreya", "Amit", "Riya", "Varun",
    "Tanvi", "Harsh", "Swati", "Rajesh", "Deepika", "Suresh", "Anjali",
    "Manish", "Neha", "Vivek", "Shweta", "Gaurav", "Poonam", "Sameer",
    "Isha", "Tarun", "Kritika", "Naveen", "Simran",
]

LAST_NAMES = [
    "Sharma", "Verma", "Singh", "Kumar", "Patel", "Gupta", "Joshi",
    "Nair", "Reddy", "Mehta", "Iyer", "Pillai", "Rao", "Bhat",
    "Chatterjee", "Mukherjee", "Banerjee", "Das", "Sen", "Roy",
    "Agarwal", "Saxena", "Srivastava", "Pandey", "Mishra",
]

PRODUCT_COMPANIES = [
    "Swiggy", "Zomato", "Flipkart", "Meesho", "CRED", "PhonePe",
    "Razorpay", "Groww", "Zepto", "Dream11", "Nykaa", "Urban Company",
    "Lenskart", "BrowserStack", "Postman", "Freshworks", "Zoho",
    "InMobi", "MakeMyTrip", "OYO", "PolicyBazaar", "Paytm",
    "ShareChat", "Dailyhunt", "Vedantu", "BYJU's", "Unacademy",
    "Google India", "Microsoft India", "Amazon India", "Adobe India",
    "ThoughtSpot", "Atlassian", "Rubrik", "Nutanix", "Cohesity",
    "AI startup", "ML startup", "Search startup", "LLM startup",
]

SERVICES_COMPANIES = [
    "TCS", "Infosys", "Wipro", "HCL Technologies", "Cognizant",
    "Tech Mahindra", "Mphasis", "Hexaware", "Mindtree", "LTIMindtree",
    "Persistent Systems", "Cyient", "NIIT Technologies", "Capgemini",
]

AI_TITLES = [
    "Senior AI Engineer", "AI Engineer", "ML Engineer", "Senior ML Engineer",
    "NLP Engineer", "Applied Scientist", "Research Scientist",
    "Search Engineer", "Recommendation Systems Engineer",
    "Senior NLP Engineer", "AI Research Engineer",
    "Founding AI Engineer", "Staff ML Engineer", "Principal AI Engineer",
    "LLM Engineer", "Generative AI Engineer",
]

ADJACENT_TITLES = [
    "Data Scientist", "Senior Data Scientist", "Backend Engineer",
    "Senior Software Engineer", "Software Engineer",
    "Full Stack Engineer", "Data Engineer",
]

NON_TECH_TITLES = [
    "HR Manager", "Marketing Executive", "Sales Manager",
    "Content Writer", "Graphic Designer", "Operations Manager",
    "Financial Analyst", "Accountant", "Business Development",
]

LOCATIONS = [
    ("Noida", 0.1), ("Pune", 0.1), ("Bangalore", 0.25),
    ("Hyderabad", 0.15), ("Mumbai", 0.1), ("Delhi", 0.1),
    ("Gurgaon", 0.08), ("Chennai", 0.07), ("Kolkata", 0.03),
    ("Jaipur", 0.01), ("Remote", 0.01),
]

AI_SKILLS = [
    "LLM", "RAG", "LangChain", "LangGraph", "Vector Search",
    "Semantic Search", "NLP", "Transformers", "HuggingFace",
    "Fine-tuning", "LoRA", "QLoRA", "Embeddings", "Pinecone",
    "Weaviate", "FAISS", "Qdrant", "Prompt Engineering",
    "Recommendation Systems", "Information Retrieval",
    "Hybrid Retrieval", "Re-ranking", "Dense Retrieval",
    "Vector Representations", "ColBERT", "Bi-encoder",
    "OpenAI", "GPT-4", "BERT", "T5", "Multi-agent", "GenAI",
]

GENERAL_AI_SKILLS = [
    "Python", "PyTorch", "TensorFlow", "Scikit-learn", "Pandas",
    "NumPy", "FastAPI", "Docker", "Kubernetes", "AWS", "GCP",
    "Machine Learning", "Deep Learning", "Neural Networks",
    "MLOps", "Data Science", "SQL", "Spark",
]

CV_SKILLS = [
    "Computer Vision", "Object Detection", "Image Classification",
    "OpenCV", "YOLO", "Robotics", "LiDAR", "Autonomous Driving",
]


def weighted_choice(choices):
    items, weights = zip(*choices)
    r = random.random()
    cumulative = 0.0
    for item, weight in zip(items, weights):
        cumulative += weight
        if r <= cumulative:
            return item
    return items[-1]


def generate_candidate(idx, profile_type="mixed"):
    """Generate a single candidate profile."""
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    location = weighted_choice(LOCATIONS)
    relocate = random.choice([True, True, True, False])

    yoe = round(random.uniform(0.5, 18), 1)

    if profile_type == "ideal":
        title = random.choice(AI_TITLES[:8])
        companies = [random.choice(PRODUCT_COMPANIES) for _ in range(random.randint(1, 3))]
        n_ai_skills = random.randint(6, 12)
        skills = random.sample(AI_SKILLS, min(n_ai_skills, len(AI_SKILLS)))
        skills += random.sample(GENERAL_AI_SKILLS, random.randint(2, 5))
        summary = (f"Experienced {title} with {int(yoe)} years building production "
                   f"LLM systems, RAG pipelines, and semantic search. Expert in "
                   f"information retrieval, vector databases, and hybrid retrieval "
                   f"architectures. Passionate about building AI-native search backends.")
        yoe = round(random.uniform(5, 9), 1)

    elif profile_type == "good":
        title = random.choice(AI_TITLES[4:] + ADJACENT_TITLES[:3])
        has_product = random.random() > 0.3
        companies = (
            [random.choice(PRODUCT_COMPANIES)] +
            [random.choice(SERVICES_COMPANIES)] if has_product
            else [random.choice(PRODUCT_COMPANIES) for _ in range(2)]
        )
        n_ai_skills = random.randint(3, 7)
        skills = random.sample(AI_SKILLS, min(n_ai_skills, len(AI_SKILLS)))
        skills += random.sample(GENERAL_AI_SKILLS, random.randint(3, 6))
        summary = (f"{title} with {int(yoe)} years of experience in ML systems "
                   f"and natural language processing. Worked on search and recommendation "
                   f"features at scale.")
        yoe = round(random.uniform(3, 10), 1)

    elif profile_type == "services":
        title = random.choice(ADJACENT_TITLES)
        companies = [random.choice(SERVICES_COMPANIES) for _ in range(random.randint(1, 4))]
        n_ai_skills = random.randint(1, 4)
        skills = random.sample(GENERAL_AI_SKILLS, min(n_ai_skills, len(GENERAL_AI_SKILLS)))
        summary = f"Software engineer with {int(yoe)} years at IT services companies."

    elif profile_type == "cv_only":
        title = "Computer Vision Engineer"
        companies = [random.choice(PRODUCT_COMPANIES + SERVICES_COMPANIES)]
        skills = random.sample(CV_SKILLS, random.randint(3, 6))
        skills += random.sample(GENERAL_AI_SKILLS, random.randint(1, 3))
        summary = f"Computer vision specialist with expertise in object detection and image segmentation."

    elif profile_type == "non_tech":
        title = random.choice(NON_TECH_TITLES)
        companies = [random.choice(PRODUCT_COMPANIES + SERVICES_COMPANIES)]
        skills = ["Communication", "MS Office", "Excel", "Teamwork"]
        summary = f"Professional with {int(yoe)} years of experience."

    else:  # mixed / average
        title = random.choice(ADJACENT_TITLES + AI_TITLES[-6:])
        has_product = random.random() > 0.5
        companies = (
            [random.choice(PRODUCT_COMPANIES), random.choice(SERVICES_COMPANIES)]
            if has_product else [random.choice(SERVICES_COMPANIES) for _ in range(2)]
        )
        n_ai_skills = random.randint(0, 5)
        skills = random.sample(AI_SKILLS, min(n_ai_skills, len(AI_SKILLS)))
        skills += random.sample(GENERAL_AI_SKILLS, random.randint(2, 5))
        summary = f"{title} with {int(yoe)} years of software development experience."

    experience = []
    for i, company in enumerate(companies):
        exp_yoe = round(yoe / len(companies) + random.uniform(-0.5, 0.5), 1)
        experience.append({
            "company": company,
            "title": title if i == 0 else random.choice(ADJACENT_TITLES),
            "duration_years": max(0.5, exp_yoe),
            "description": f"Worked on core AI/ML systems." if i == 0 else "Software development.",
        })

    return {
        "id": f"CAND_{idx:07d}",
        "name": name,
        "email": f"{name.lower().replace(' ', '.')}_{idx}@email.com",
        "current_title": title,
        "years_of_experience": yoe,
        "location": location,
        "willing_to_relocate": relocate,
        "skills": list(set(skills)),
        "summary": summary,
        "experience": experience,
        "linkedin_url": f"https://linkedin.com/in/{name.lower().replace(' ', '-')}-{idx}",
    }


def generate_dataset(output_path, n=100000):
    """Generate n candidate profiles with realistic distribution."""
    # Distribution of profile types
    type_distribution = [
        ("ideal", 0.03),      # 3%  — perfect candidates
        ("good", 0.12),       # 12% — solid candidates
        ("mixed", 0.30),      # 30% — average
        ("services", 0.30),   # 30% — services-only (should be gated)
        ("cv_only", 0.10),    # 10% — CV/speech specialists
        ("non_tech", 0.15),   # 15% — non-technical
    ]

    print(f"Generating {n:,} candidate profiles...")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for i in range(1, n + 1):
            profile_type = weighted_choice(type_distribution)
            candidate = generate_candidate(i, profile_type)
            f.write(json.dumps(candidate) + "\n")
            if i % 10000 == 0:
                print(f"  Generated {i:,} / {n:,} ...")

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n✅ Dataset saved: {output_path} ({size_mb:.1f} MB)")
    print(f"   Distribution: {dict(type_distribution)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="candidates_100k.jsonl")
    parser.add_argument("--n", type=int, default=100000)
    args = parser.parse_args()
    generate_dataset(args.output, args.n)
