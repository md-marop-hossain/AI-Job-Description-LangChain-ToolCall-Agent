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

# Modern LangChain imports
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI


class JobParams:
    def __init__(self, job_title: str, location: str, experience: int):
        self.job_title = job_title
        self.location = location
        self.experience = experience


class IndeedAPIClient:
    """Optimized API client for Indeed scraping"""
    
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
        """Fetch job listings with optimized API usage"""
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


# Global API client instance
api_client = IndeedAPIClient()


# Modern LangChain tool definition using @tool decorator
@tool
def indeed_job_scraper(job_title: str, location: str, limit: int = 2) -> str:
    """
    Fetch job postings from Indeed using HasData API with parallel processing.
    
    Args:
        job_title: The job title to search for
        location: The location to search in
        limit: Maximum number of jobs to fetch (default: 2)
        
    Returns:
        JSON string containing detailed job information
    """
    try:
        start_time = time.time()
        
        if not job_title or not location:
            return "Error: job_title and location are required"

        # Step 1: Fast listing fetch
        job_urls = api_client.fetch_job_listings(job_title, location, limit)
        if not job_urls:
            return f"No job listings found for '{job_title}' in '{location}'"

        # Step 2: Parallel details fetch
        detailed_jobs = api_client.fetch_job_details_parallel(job_urls)
        if not detailed_jobs:
            return "No detailed job information could be retrieved"

        # Select the most detailed job (by description length)
        best_job = max(detailed_jobs, key=lambda x: len(x.get("description", "")))
        
        end_time = time.time()
        print(f"🚀 Tool execution completed in {end_time - start_time:.2f}s")
        
        # Return the best job
        return json.dumps(best_job, indent=2)
        
    except Exception as e:
        return f"Error in indeed_job_scraper: {str(e)}"


class ModernJobDescriptionGenerator:
    """Modern LangChain implementation with prompt templates and tool calling agent"""
    
    def __init__(self):
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Initialize LLM with optimized settings
        self.llm = ChatOpenAI(
            temperature=0,
            model="gpt-3.5-turbo",
            openai_api_key=self.openai_api_key,
            max_tokens=2500,
            request_timeout=30,
        )
        
        # Define tools list
        self.tools = [indeed_job_scraper]
        
        # Create modern prompt template
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system", 
                """You are an expert job description generator. Your task is to:

1. Use the indeed_job_scraper tool to fetch job data
2. Generate a complete, professional job description in EXACT JSON format
3. Return ONLY valid JSON with no markdown formatting or explanations

You must infer missing information professionally from the job data provided.

CRITICAL: Your response must be ONLY valid JSON in this exact structure:
{{
  "timestamp": "ISO_TIMESTAMP",
  "params": {{
    "job_title": "EXTRACTED_TITLE",
    "industry": "INFERRED_INDUSTRY",
    "Education": "INFERRED_EDUCATION_LEVEL", 
    "company_name": "EXTRACTED_COMPANY",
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

Be thorough and professional in your generation."""
            ),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        # Create modern tool calling agent
        self.agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=False,
            max_iterations=3,
            early_stopping_method="generate",
            handle_parsing_errors=True,
            return_intermediate_steps=False,
        )
        
        # Initialize chat memory for conversation history
        self.memory = InMemoryChatMessageHistory(session_id="job-generation-session")
        
        # Create agent with chat history
        self.agent_with_memory = RunnableWithMessageHistory(
            self.agent_executor,
            lambda session_id: self.memory,
            input_messages_key="input",
            history_messages_key="chat_history",
        )

    def create_generation_request(self, params: JobParams) -> str:
        """Create the user request for job generation"""
        return f"""Please generate a job description with the following parameters:
- Job Title: {params.job_title}
- Location: {params.location}  
- Experience Level: {params.experience} years

Use the indeed_job_scraper tool to fetch real job data, then create a comprehensive job description in the exact JSON format specified in your instructions."""

    def generate_job_description(self, job_title: str, location: str, experience: int) -> Dict[str, Any]:
        """Generate job description using modern LangChain approach"""
        params = JobParams(job_title, location, experience)
        user_request = self.create_generation_request(params)
        
        try:
            print("🤖 Starting modern LangChain job description generation...")
            start_time = time.time()

            # Configure session for memory
            config = {"configurable": {"session_id": "job-generation-session"}}
            
            # Invoke agent with memory support
            response = self.agent_with_memory.invoke(
                {"input": user_request}, 
                config
            )
            
            generation_time = time.time() - start_time
            print(f"⚡ Agent completed in {generation_time:.2f}s")

            # Extract output from response
            output = response.get("output", "")
            if not output:
                print("❌ No output received from agent")
                return None
            
            # Clean response
            cleaned_response = output.strip()
            
            # Remove markdown formatting if present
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
                
                # Try to extract JSON from response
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

    def generate_with_conversation_context(self, job_title: str, location: str, experience: int, 
                                         additional_requirements: str = None) -> Dict[str, Any]:
        """Generate job description with conversation context and additional requirements"""
        params = JobParams(job_title, location, experience)
        
        # First request
        user_request = self.create_generation_request(params)
        
        # Add additional requirements if provided
        if additional_requirements:
            user_request += f"\n\nAdditional requirements: {additional_requirements}"
        
        config = {"configurable": {"session_id": "job-generation-session"}}
        
        try:
            print("🤖 Generating job description with conversation context...")
            response = self.agent_with_memory.invoke({"input": user_request}, config)
            
            # Process the response similar to generate_job_description
            output = response.get("output", "").strip()
            
            if output.startswith("```json"):
                output = output[7:]
            elif output.startswith("```"):
                output = output[3:]
            if output.endswith("```"):
                output = output[:-3]
            
            output = output.strip()
            
            return json.loads(output)
            
        except Exception as e:
            print(f"❌ Error in conversation generation: {e}")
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
            print(f"✅ Job description saved to: {filename}")
            return filename
        except Exception as e:
            print(f"❌ Error saving file: {e}")
            return None


def main():
    print("🚀 Modern LangChain Job Description Generator")
    print("=" * 70)

    try:
        overall_start = time.time()
        generator = ModernJobDescriptionGenerator()

        job_title = "Machine Learning Engineer"
        location = "Dhaka, Bangladesh"
        experience = 5

        print(f"📋 Job Parameters:")
        print(f"   Title: {job_title}")
        print(f"   Location: {location}")
        print(f"   Experience: {experience} years")
        print("-" * 70)

        # Example 1: Basic generation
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
                
                # Example 2: Generation with additional requirements
                print("\n🔄 Testing conversation context...")
                additional_job = generator.generate_with_conversation_context(
                    job_title="Data Scientist",
                    location="Remote",
                    experience=3,
                    additional_requirements="Must have experience with MLOps and cloud platforms"
                )
                
                if additional_job:
                    print("✅ Conversation context generation successful!")
                else:
                    print("❌ Conversation context generation failed")
                    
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