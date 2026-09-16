from django.shortcuts import render


def home_view(request):
    """Main portfolio landing page for Dali Ben Jemaa"""
    context = {
        'name': 'Dali Ben Jemaa',
        'title': 'Senior Data Scientist / AI Expert',
        'tagline': 'Architecting and deploying high-impact AI, predictive modeling, and scalable recommendation systems across banking, retail, and global organizations.',
        'email': 'dali.benjemaa@yahoo.com',
        'location': 'Montréal, QC, Canada',
        'github': 'https://github.com/dali-benj',
        'linkedin': 'https://linkedin.com/in/dalibenjemaa',
        'stats': [
            {'value': '9+', 'label': 'Years of Experience', 'sub': 'Applied AI & Data Science'},
            {'value': '$1M+', 'label': 'Cost Savings Delivered', 'sub': 'ML Forecasting & Optimization'},
            {'value': '10+', 'label': 'Countries Analyzed', 'sub': 'ITU / UNICEF Giga Initiative'},
            {'value': '50%', 'label': 'Runtime Reduction', 'sub': 'Big Data Pipeline Optimization'},
        ],
        'skill_categories': [
            {
                'category': 'AI, Machine Learning & NLP',
                'icon': '🧠',
                'skills': [
                    'PyTorch', 'TensorFlow', 'Scikit-learn', 'LangChain', 'LlamaIndex',
                    'Hugging Face (Transformers)', 'Vector DBs (FAISS)', 'Generative AI & RAG',
                    'Multi-Agent Workflows', 'Fine-Tuning / LoRA'
                ]
            },
            {
                'category': 'Big Data & Cloud Platforms',
                'icon': '☁️',
                'skills': [
                    'Apache Spark', 'AWS (SageMaker, S3, EC2)', 'Docker', 'Hadoop (HDFS)',
                    'Hive', 'QGIS', 'CI/CD Pipelines'
                ]
            },
            {
                'category': 'Programming & Databases',
                'icon': '💻',
                'skills': [
                    'Python', 'SQL', 'PostgreSQL', 'Shell / Bash', 'C/C++'
                ]
            },
            {
                'category': 'Engineering & Methodologies',
                'icon': '⚙️',
                'skills': [
                    'REST APIs', 'ETL Data Pipelines', 'Kedro', 'System Optimization',
                    'Agile (Scrum & Kanban)', 'Object-Oriented Design'
                ]
            }
        ],
        'experience': [
            {
                'position': 'Data Scientist & School Connectivity Coordinator',
                'company': 'International Telecommunication Union (ITU / UNICEF - Giga Initiative)',
                'location': 'Montréal, QC',
                'duration': 'Sep 2025 – Jul 2026',
                'badge': 'Global Impact',
                'bullets': [
                    'Directed the end-to-end connectivity analysis cycle across 10+ countries for the Giga initiative (ITU/UNICEF), leading technical coordination with government agencies and delivering executive strategic roadmaps.',
                    'Facilitated high-level cross-functional collaboration between internal data science experts, Giga country relations teams, and UNICEF partners to streamline multi-continent data acquisition and pipeline execution.',
                    'Conducted rigorous quality audits and validation checks on national infrastructure datasets across multiple continents, pinpointing critical gaps to guide nationwide school connectivity investments.',
                    'Optimized data collection workflows and engineered standardized executive visual reporting dashboards for international institutional partners.'
                ]
            },
            {
                'position': 'Senior Data Scientist',
                'company': 'Société Générale',
                'location': 'Paris, France',
                'duration': 'Jan 2022 – Dec 2024',
                'badge': 'Banking & Recommendation Engines',
                'bullets': [
                    'Engineered core production modules for enterprise recommendation engines in Python, applying advanced feature engineering and hyperparameter optimization techniques.',
                    'Architected and deployed a scalable real-time tracking and data ingestion architecture using Python and Apache Spark, delivering operational metrics to custom business dashboards.',
                    'Refactored legacy data extraction and feature computation pipelines, achieving a 50% reduction in total end-to-end execution time.',
                    'Expanded the recommendation engine\'s reach by integrating 25% additional active banking clients into the predictive model.'
                ]
            },
            {
                'position': 'Data Scientist',
                'company': 'Infor',
                'location': 'Tunis, Tunisia',
                'duration': 'Aug 2017 – Dec 2021',
                'badge': 'Enterprise Retail & Cloud ML',
                'bullets': [
                    'Built custom machine-learning sales forecasting modules for major US retail enterprises, generating over $1M+ in verified savings.',
                    'Architected an end-to-end predictive maintenance application analyzing industrial equipment telemetry; developed Python processing backends and REST APIs deployed on AWS SageMaker for client maintenance scheduling integration.',
                    'Engineered domain-specific features and systematically optimized ML models, reducing error rates by 5% to 10%.',
                    'Automated reporting and ETL pipelines, cutting manual monitoring overhead by 90%.',
                    'Designed NLP-based product attributes and implemented scalable web scraping infrastructure (Bash, Selenium) to enrich product catalog data.'
                ]
            }
        ],
        'education': [
            {
                'degree': 'Master\'s in Software Engineering (Maîtrise en génie logiciel)',
                'school': 'École de technologie supérieure (ÉTS)',
                'location': 'Montréal, QC',
                'duration': 'Sep 2025 – Sep 2027',
                'focus': 'Advanced Software Systems, Scalable Architectures & Applied AI'
            },
            {
                'degree': 'National Engineering Degree in Telecommunications',
                'school': 'École supérieure des communications de Tunis (Sup\'Com)',
                'location': 'Tunis, Tunisia',
                'duration': 'Sep 2014 – Jun 2017',
                'focus': 'Telecommunications & Computer Systems Engineering'
            },
            {
                'degree': 'Undergraduate Degree in Mathematics & Physics (CPGE)',
                'school': 'Institut préparatoire aux études d\'ingénieur de Tunis (IPEIT), Université de Tunis',
                'location': 'Tunis, Tunisia',
                'duration': 'Sep 2012 – Jun 2014',
                'focus': 'Intensive Mathematics & Physics Foundations'
            }
        ],
        'languages': [
            {'language': 'French', 'level': 'Native / Langue maternelle', 'flag': '🇫🇷'},
            {'language': 'English', 'level': 'Fluent / Courant', 'flag': '🇬🇧'},
            {'language': 'Arabic', 'level': 'Native / Langue maternelle', 'flag': '🇹🇳'}
        ],
        'featured_project': {
            'title': 'Live RAG-Powered Q&A System',
            'subtitle': 'Retrieval-Augmented Generation with DeepSeek & Tavily Search',
            'description': 'A production-ready RAG application hosted live on this website. Integrates LangChain, FAISS vector embeddings, the DeepSeek LLM, and real-time Tavily search to answer complex questions with cited web and local sources.',
            'tech_stack': ['Python', 'Django', 'LangChain', 'FAISS', 'Tavily Search API', 'DeepSeek API', 'Docker'],
            'demo_url': '/rag/',
            'github_url': 'https://github.com/dali-benj/daliBenJDotCom'
        }
    }
    return render(request, 'portfolio/home.html', context)
