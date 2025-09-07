import os
import sys
import json
import time
import requests
from datetime import datetime
from urllib.parse import quote, urlparse, parse_qs
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

class IndeedAPIClient:
    """API client for Indeed scraping"""
    def __init__(self):
        self.api_key = os.getenv('HASDATA_API_KEY')
        if not self.api_key:
            raise ValueError("HASDATA_API_KEY not found in environment variables")
        self.headers = {'Content-Type': 'application/json', 'x-api-key': self.api_key}

    def _normalize_job_url(self, url: str) -> str:
        try:
            parsed = urlparse(url)
            qs = parse_qs(parsed.query)
            jk = (qs.get("jk") or [None])[0] or (qs.get("vjk") or [None])[0]
            if jk:
                return f"https://www.indeed.com/viewjob?jk={jk}"
            if "/m/viewjob" in url:
                return url.replace("/m/viewjob", "/viewjob", 1)
        except Exception:
            pass
        return url

    def fetch_job_listings(self, job_title: str, location: str, limit: int = 2) -> List[str]:
        """Fetch job listings"""
        collected = []
        seen = set()
        url = (
            "https://api.hasdata.com/scrape/indeed/listing"
            f"?keyword={quote(job_title)}&location={quote(location)}&domain=www.indeed.com&start=0"
        )
        try:
            print(f"🔍 Fetching job listings for '{job_title}' in '{location}'...")
            resp = requests.get(url, headers=self.headers, timeout=20)
            resp.raise_for_status()
            data = resp.json() or {}
            jobs = data.get("jobs", []) or []
            if not jobs:
                return []
            for job in jobs:
                job_url = job.get("url")
                if job_url and job_url not in seen and len(collected) < limit:
                    seen.add(job_url)
                    collected.append(job_url)
            print(f"📄 Found {len(collected)} job listings")
            return collected
        except Exception as e:
            print(f"Error fetching listings: {e}")
            return []

    def fetch_job_details_parallel(self, job_urls: List[str]) -> List[Dict[str, Any]]:
        """Fetch job details in parallel"""
        detailed_jobs = []
        def fetch_single_job(job_url: str) -> Dict[str, Any]:
            normalized_url = self._normalize_job_url(job_url)
            url = f"https://api.hasdata.com/scrape/indeed/job?url={quote(normalized_url)}"
            try:
                resp = requests.get(url, headers=self.headers, timeout=20)
                resp.raise_for_status()
                data = resp.json() or {}
                job_data = data.get("job", data)
                return {
                    "title": job_data.get("title") or job_data.get("jobTitle", ""),
                    "company": job_data.get("company") or job_data.get("companyName", ""),
                    "location": job_data.get("location") or job_data.get("jobLocation", ""),
                    "description": (
                        job_data.get("description") or
                        job_data.get("jobDescription") or
                        job_data.get("full_description", "")
                    ),
                    "url": normalized_url,
                    "source_url": job_url
                }
            except Exception as e:
                print(f"Warning: Could not fetch details for one job: {e}")
                return {}
        if not job_urls:
            return []
        print(f"⚡ Fetching details for {len(job_urls)} jobs in parallel...")
        with ThreadPoolExecutor(max_workers=min(len(job_urls), 3)) as executor:
            future_to_url = {executor.submit(fetch_single_job, url): url for url in job_urls}
            for future in as_completed(future_to_url):
                try:
                    job_details = future.result()
                    if job_details and job_details.get("description"):
                        detailed_jobs.append(job_details)
                except Exception as e:
                    print(f"Warning: Error processing job result: {e}")
        print(f"✅ Successfully fetched {len(detailed_jobs)} detailed jobs")
        return detailed_jobs

api_client = IndeedAPIClient()

@tool
def indeed_job_scraper(job_title: str, location: str, limit: int = 1) -> str:
    """
    Fetch job postings from Indeed using HasData API with parallel processing.
    """
    try:
        start_time = time.time()
        if not job_title or not location:
            return "Error: job_title and location are required"
        job_urls = api_client.fetch_job_listings(job_title, location, limit)
        if not job_urls:
            return f"No job listings found for '{job_title}' in '{location}'"
        detailed_jobs = api_client.fetch_job_details_parallel(job_urls)
        if not detailed_jobs:
            return "No detailed job information could be retrieved"
        best_job = max(detailed_jobs, key=lambda x: len(x.get("description", "")))
        end_time = time.time()
        print(f"🚀 Tool execution completed in {end_time - start_time:.2f}s")
        return json.dumps(best_job, indent=2)
    except Exception as e:
        return f"Error in indeed_job_scraper: {str(e)}"

class JobDescriptionGenerator:
    """Job description generator using LangChain"""
    def __init__(self):
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        self.llm = ChatOpenAI(
            temperature=0.1,
            model="gpt-3.5-turbo",
            openai_api_key=self.openai_api_key,
            max_tokens=2500,
            request_timeout=30,
        )
        self.tools = [indeed_job_scraper]
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system", 
                """You are an expert job description generator. Your task is to:

1. Use the indeed_job_scraper tool to fetch job data
2. Generate a complete, professional job description in EXACT JSON format
3. Return ONLY valid JSON with no markdown formatting or explanations

IMPORTANT: If the tool returns "No job listings found" or similar messages, you MUST still generate a professional job description based on the job title and location provided using your knowledge of typical requirements for that role.

You must infer missing information professionally from the job data provided or from industry standards.

CRITICAL: Your response must ALWAYS be ONLY valid JSON in this exact structure, regardless of whether real job data was found:
{{
  "timestamp": "ISO_TIMESTAMP",
  "data_source": "real_job_data" or "generated_from_industry_knowledge",
  "params": {{
    "job_title": "EXTRACTED_OR_PROVIDED_TITLE",
    "industry": "INFERRED_INDUSTRY",
    "Education": "INFERRED_EDUCATION_LEVEL", 
    "company_name": "EXTRACTED_OR_SAMPLE_COMPANY",
    "location_type": "Remote/Hybrid/Onsite",
    "experience": "EXPERIENCE_YEARS",
    "required_skills": ["SKILL1", "SKILL2", "SKILL3"],
    "preferred_skills": ["SKILL4", "SKILL5", "SKILL6"]
  }},
  "outputs": {{
    "sections": {{
      "Executive Summary": "Brief professional overview",
      "Key Responsibilities": ["Responsibility 1", "Responsibility 2", "Responsibility 3", "Responsibility 4", "Responsibility 5"],
      "Required Qualifications": ["Qualification 1", "Qualification 2", "Qualification 3", "Qualification 4"],
      "Preferred Qualifications": ["Preference 1", "Preference 2", "Preference 3"],
      "What We Offer": ["Benefit 1", "Benefit 2", "Benefit 3", "Benefit 4"],
      "skills": ["All relevant skills combined"]
    }}
  }}
}}

NEVER respond with plain text like "I couldn't find jobs" - ALWAYS generate the JSON structure above. If no real job data is available, use industry-standard knowledge to create a comprehensive job description. Be thorough and professional in your generation."""
            ),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        self.agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=False,
            max_iterations=3,
            early_stopping_method="generate",
            handle_parsing_errors=True,
            return_intermediate_steps=False,
        )

    def generate_job_description(self, job_title: str, location: str, experience: int) -> Dict[str, Any]:
        """Generate job description"""
        user_request = f"""Please generate a job description with the following parameters:
- Job Title: {job_title}
- Location: {location}
- Experience Level: {experience} years

Use the indeed_job_scraper tool to fetch real job data, then create a comprehensive job description in the exact JSON format specified in your instructions."""
        try:
            print("Starting job description generation...")
            start_time = time.time()
            response = self.agent_executor.invoke({"input": user_request})
            generation_time = time.time() - start_time
            print(f"Agent completed in {generation_time:.2f}s")
            output = response.get("output", "")
            if not output:
                print("No output received from agent")
                return None
            cleaned_response = output.strip()
            if cleaned_response.startswith("```json"):
                cleaned_response = cleaned_response[7:]
            elif cleaned_response.startswith("```"):
                cleaned_response = cleaned_response[3:]
            if cleaned_response.endswith("```"):
                cleaned_response = cleaned_response[:-3]
            cleaned_response = cleaned_response.strip()
            try:
                job_description = json.loads(cleaned_response)
                print(f"Successfully generated job description")
                return job_description
            except json.JSONDecodeError as e:
                print(f"JSON parsing error: {e}")
                print(f"Response preview: {cleaned_response[:300]}...")
                try:
                    start_idx = cleaned_response.find('{')
                    end_idx = cleaned_response.rfind('}') + 1
                    if start_idx >= 0 and end_idx > start_idx:
                        json_part = cleaned_response[start_idx:end_idx]
                        job_description = json.loads(json_part)
                        print("Recovered JSON from response")
                        return job_description
                except:
                    pass
                return None
        except Exception as e:
            print(f"Error generating job description: {e}")
            return None

    def save_job_description(self, job_description: Dict[str, Any], job_title: str, location: str) -> str:
        """Save job description to file"""
        os.makedirs("data", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_title_clean = job_title.replace(" ", "_").replace("/", "_")
        location_clean = location.replace(" ", "_").replace(",", "").replace("/", "_")
        filename = f"data/job_description_{job_title_clean}_{location_clean}_{timestamp}.json"
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(job_description, f, indent=2, ensure_ascii=False)
            print(f"Job description saved to: {filename}")
            return filename
        except Exception as e:
            print(f"Error saving file: {e}")
            return None

def main():
    print("🚀 Job Description Generator")
    print("=" * 70)
    try:
        overall_start = time.time()
        generator = JobDescriptionGenerator()
        job_title = "data scientist"
        location = "us"
        experience = 2
        print(f"   Job Parameters:")
        print(f"   Title: {job_title}")
        print(f"   Location: {location}")
        print(f"   Experience: {experience} years")
        print("-" * 70)
        job_description = generator.generate_job_description(
            job_title=job_title,
            location=location,
            experience=experience
        )
        if job_description:
            total_time = time.time() - overall_start
            print("\n" + "=" * 70)
            print(f"SUCCESS: Job description generated in {total_time:.2f}s!")
            print("=" * 70)
            filename = generator.save_job_description(job_description, job_title, location)
            if filename:
                print(f"\n Preview of generated job description:")
                print("-" * 50)
                print(json.dumps(job_description, indent=2)[:1000] + "...")
                print("\n" + "=" * 70)
                print("Process completed successfully!")
                print(f"Total execution time: {total_time:.2f}s")
                print("=" * 70)
            else:
                print("Failed to save job description")
        else:
            print("Failed to generate job description")
    except KeyboardInterrupt:
        print("\n\n Operation cancelled by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n An error occurred: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
