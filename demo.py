import os
import sys
import json
import time
import requests
from datetime import datetime
from urllib.parse import quote, urlparse, parse_qs
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from langchain.tools import BaseTool
from langchain.agents import initialize_agent, AgentType
from langchain_openai import ChatOpenAI
from langchain.schema import AgentAction, AgentFinish
from langchain.agents import AgentExecutor


class JobParams:
    def __init__(self, job_title: str, location: str, experience: int):
        self.job_title = job_title
        self.location = location
        self.experience = experience


class OptimizedIndeedScraperTool(BaseTool):
    name: str = "indeed_job_scraper"
    description: str = """
    Fetch job postings from Indeed using HasData API with parallel processing.
    Input should be a JSON string with: job_title, location, limit (default 2).
    Returns detailed job information including title, company, location, and full description.
    """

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

    def _fetch_job_listings_fast(self, api_key: str, job_title: str, location: str, limit: int = 2) -> List[str]:
        """Optimized to get more jobs in fewer API calls"""
        headers = {'Content-Type': 'application/json', 'x-api-key': api_key}
        collected = []
        seen = set()
        
        # Get more jobs in single call to reduce API requests
        url = (
            "https://api.hasdata.com/scrape/indeed/listing"
            f"?keyword={quote(job_title)}&location={quote(location)}&domain=www.indeed.com&start=0"
        )
        
        try:
            print(f"🔍 Fetching job listings for '{job_title}' in '{location}'...")
            resp = requests.get(url, headers=headers, timeout=20)  # Reduced timeout
            resp.raise_for_status()
            
            data = resp.json() or {}
            jobs = data.get("jobs", []) or []
            
            if not jobs:
                return []
            
            # Collect unique URLs up to limit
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

    def _fetch_job_details_parallel(self, api_key: str, job_urls: List[str]) -> List[Dict[str, Any]]:
        """Fetch job details in parallel using ThreadPoolExecutor"""
        headers = {'Content-Type': 'application/json', 'x-api-key': api_key}
        detailed_jobs = []
        
        def fetch_single_job(job_url: str) -> Dict[str, Any]:
            normalized_url = self._normalize_job_url(job_url)
            url = f"https://api.hasdata.com/scrape/indeed/job?url={quote(normalized_url)}"
            
            try:
                resp = requests.get(url, headers=headers, timeout=20)  # Reduced timeout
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
        
        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=min(len(job_urls), 3)) as executor:
            # Submit all jobs for parallel processing
            future_to_url = {executor.submit(fetch_single_job, url): url for url in job_urls}
            
            # Collect results as they complete
            for future in as_completed(future_to_url):
                try:
                    job_details = future.result()
                    if job_details and job_details.get("description"):
                        detailed_jobs.append(job_details)
                except Exception as e:
                    print(f"Warning: Error processing job result: {e}")
        
        print(f"✅ Successfully fetched {len(detailed_jobs)} detailed jobs")
        return detailed_jobs

    def _run(self, query: str) -> str:
        try:
            start_time = time.time()
            
            if isinstance(query, str):
                params = json.loads(query)
            else:
                params = query
                
            job_title = params.get("job_title", "")
            location = params.get("location", "")
            limit = params.get("limit", 2)
            
            if not job_title or not location:
                return "Error: job_title and location are required"
            
            api_key = os.getenv('HASDATA_API_KEY')
            if not api_key:
                return "Error: HASDATA_API_KEY not found in environment variables"

            # Step 1: Fast listing fetch
            job_urls = self._fetch_job_listings_fast(api_key, job_title, location, limit)
            if not job_urls:
                return f"No job listings found for '{job_title}' in '{location}'"

            # Step 2: Parallel details fetch
            detailed_jobs = self._fetch_job_details_parallel(api_key, job_urls)
            if not detailed_jobs:
                return "No detailed job information could be retrieved"

            # Select the most detailed job (by description length)
            best_job = max(detailed_jobs, key=lambda x: len(x.get("description", "")))
            
            end_time = time.time()
            print(f"🚀 Tool execution completed in {end_time - start_time:.2f}s")
            
            # Return only the best job to reduce token usage
            return json.dumps([best_job], indent=2)
            
        except Exception as e:
            return f"Error in indeed_job_scraper: {str(e)}"


class OptimizedJobDescriptionGenerator:
    def __init__(self):
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Optimized LLM settings for speed
        self.llm = ChatOpenAI(
            temperature=0,
            model="gpt-3.5-turbo",  # Faster than gpt-4o-mini
            openai_api_key=self.openai_api_key,
            max_tokens=2000,  # Limit response length for faster generation
            request_timeout=30,  # Reduced timeout
        )
        
        self.tools = [OptimizedIndeedScraperTool()]
        
        # Optimized agent settings
        self.agent = initialize_agent(
            self.tools,
            self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=False,  # Disable verbose output for speed
            max_iterations=2,  # Reduced iterations
            early_stopping_method="generate",
            handle_parsing_errors=True,
            return_intermediate_steps=False,  # Don't return intermediate steps
        )

    def create_optimized_prompt(self, params: JobParams) -> str:
        """Streamlined prompt for faster processing"""
        return f"""You are a professional job description generator. Your task is simple and direct:

1. Use the indeed_job_scraper tool with: {{"job_title": "{params.job_title}", "location": "{params.location}", "limit": 2}}
2. Take the job data and create a complete job description in the EXACT JSON format below
3. Return ONLY the JSON - no explanations, no markdown formatting

CRITICAL: Your response must be ONLY valid JSON in this exact structure:

{{
  "timestamp": "{datetime.now().isoformat()}",
  "params": {{
    "job_title": "{params.job_title}",
    "industry": "INFER_FROM_JOB_DATA",
    "Education": "INFER_EDUCATION_LEVEL",
    "company_name": "EXTRACT_COMPANY_NAME",
    "location_type": "Remote/Hybrid/Onsite",
    "experience": {params.experience},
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

Start by calling the tool now."""

    def generate_job_description(self, job_title: str, location: str, experience: int) -> Dict[str, Any]:
        params = JobParams(job_title, location, experience)
        prompt = self.create_optimized_prompt(params)
        
        try:
            print("🤖 Starting optimized job description generation...")
            start_time = time.time()

            # Single agent invocation with optimized settings
            response = self.agent.invoke({"input": prompt})
            
            generation_time = time.time() - start_time
            print(f"⚡ Agent completed in {generation_time:.2f}s")

            # Extract and clean response
            if isinstance(response, dict) and 'output' in response:
                cleaned_response = response['output'].strip()
            else:
                cleaned_response = str(response).strip()
            
            # Remove any markdown formatting
            if cleaned_response.startswith("```json"):
                cleaned_response = cleaned_response[7:]
            elif cleaned_response.startswith("```"):
                cleaned_response = cleaned_response[3:]
            if cleaned_response.endswith("```"):
                cleaned_response = cleaned_response[:-3]
            
            cleaned_response = cleaned_response.strip()

            try:
                job_description = json.loads(cleaned_response)
                print(f"✅ Successfully generated job description")
                return job_description
            except json.JSONDecodeError as e:
                print(f"❌ JSON parsing error: {e}")
                print(f"Response preview: {cleaned_response[:300]}...")
                
                # Try to extract JSON from response if it's embedded
                try:
                    start_idx = cleaned_response.find('{')
                    end_idx = cleaned_response.rfind('}') + 1
                    if start_idx >= 0 and end_idx > start_idx:
                        json_part = cleaned_response[start_idx:end_idx]
                        job_description = json.loads(json_part)
                        print("✅ Recovered JSON from response")
                        return job_description
                except:
                    pass
                
                return None

        except Exception as e:
            print(f"❌ Error generating job description: {e}")
            return None

    def save_job_description(self, job_description: Dict[str, Any], job_title: str, location: str) -> str:
        os.makedirs("data", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_title_clean = job_title.replace(" ", "_").replace("/", "_")
        location_clean = location.replace(" ", "_").replace(",", "").replace("/", "_")
        filename = f"data/job_description_{job_title_clean}_{location_clean}_{timestamp}.json"
        
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(job_description, f, indent=2, ensure_ascii=False)
            print(f"✅ Job description saved to: {filename}")
            return filename
        except Exception as e:
            print(f"❌ Error saving file: {e}")
            return None


def main():
    print("🚀 Optimized Indeed Job Description Generator with LangChain")
    print("=" * 70)

    try:
        overall_start = time.time()
        generator = OptimizedJobDescriptionGenerator()

        job_title = "Machine Learning Engineer"
        location = "Dhaka, Bangladesh"
        experience = 5

        print(f"📋 Job Parameters:")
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
            print(f"✅ SUCCESS: Job description generated in {total_time:.2f}s!")
            print("=" * 70)

            filename = generator.save_job_description(job_description, job_title, location)

            if filename:
                print(f"\n📄 Preview of generated job description:")
                print("-" * 50)
                print(json.dumps(job_description, indent=2)[:1000] + "...")
                print("\n" + "=" * 70)
                print("🎉 Process completed successfully!")
                print(f"⚡ Total execution time: {total_time:.2f}s")
                print("=" * 70)
            else:
                print("❌ Failed to save job description")
        else:
            print("❌ Failed to generate job description")

    except KeyboardInterrupt:
        print("\n\n⏹️  Operation cancelled by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()