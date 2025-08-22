import requests
from bs4 import BeautifulSoup
from transformers import pipeline
import re
import time
from typing import List, Dict, Optional
import logging

# Sentence splitting imports with fallbacks
try:
    import spacy

    # Try to load the model, fallback to smaller model if needed
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        try:
            nlp = spacy.load("en_core_web_md")
        except OSError:
            try:
                nlp = spacy.load("en_core_web_lg")
            except OSError:
                print(
                    "Warning: No spaCy English model found. Install with: python -m spacy download en_core_web_sm"
                )
                nlp = None
    SPACY_AVAILABLE = nlp is not None
except ImportError:
    SPACY_AVAILABLE = False
    nlp = None
    


try:
    import nltk
    from nltk.tokenize import sent_tokenize
    # Download required NLTK data if not present
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download('punkt', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QAGenerator:
    def __init__(
        self, qa_model_name="deepset/roberta-base-squad2", qg_model_name="t5-small"
    ):
        """Initializes the QAGenerator with pre-trained models."""
        logger.info("Loading models...")

        # Log which sentence splitting method will be used
        if SPACY_AVAILABLE:
            logger.info("Using spaCy for sentence splitting")
        elif NLTK_AVAILABLE:
            logger.info("Using NLTK for sentence splitting")
        else:
            logger.info("Using regex fallback for sentence splitting")

        try:
            self.qa_pipeline = pipeline("question-answering", model=qa_model_name)
            logger.info(f"Q&A model loaded: {qa_model_name}")
        except Exception as e:
            logger.error(f"Failed to load Q&A model: {e}")
            raise

        try:
            self.qg_pipeline = pipeline("text2text-generation", model=qg_model_name)
            logger.info(f"Question generation model loaded: {qg_model_name}")
        except Exception as e:
            logger.warning(f"Failed to load question generation model: {e}")
            logger.info("Falling back to rule-based question generation...")
            self.qg_pipeline = None

        logger.info("Models loaded successfully!")

    def generate_qa_from_text(
        self, text: str, max_pairs: int = 10
    ) -> List[Dict[str, str]]:
        """
        Generates question and answer pairs from a given text.

        Args:
            text: Input text to generate Q&A from
            max_pairs: Maximum number of Q&A pairs to generate

        Returns:
            List of dictionaries containing question-answer pairs
        """
        # Clean and split the text
        cleaned_text = self._clean_text(text)
        sentences = self._split_into_sentences(cleaned_text)
        chunks = self._create_meaningful_chunks(sentences)

        qa_pairs = []
        processed_pairs = 0

        for chunk in chunks:
            if processed_pairs >= max_pairs:
                break

            if len(chunk.strip()) < 100:  # Skip very short chunks
                continue

            try:
                # Generate multiple Q&A pairs from each chunk
                chunk_pairs = self._generate_qa_from_chunk(chunk)
                qa_pairs.extend(chunk_pairs)
                processed_pairs += len(chunk_pairs)

                # Add small delay to avoid overwhelming the models
                time.sleep(0.1)

            except Exception as e:
                logger.warning(f"Error processing chunk: {e}")
                continue

        return qa_pairs[:max_pairs]

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove non-ASCII characters to prevent encoding issues
        text = re.sub(r"[^\x00-\x7F]+", " ", text)

        # Remove extra whitespace and normalize
        text = re.sub(r"\s+", " ", text)
        text = text.strip()

        # Remove very short lines that are likely navigation/menu items
        lines = text.split("\n")
        cleaned_lines = [line for line in lines if len(line.strip()) > 20]

        return " ".join(cleaned_lines)

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using spaCy, NLTK, or regex fallback."""
        if SPACY_AVAILABLE and nlp:
            # Use spaCy for most accurate sentence splitting
            doc = nlp(text)
            sentences = [
                sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10
            ]
            logger.debug(
                f"Used spaCy for sentence splitting: {len(sentences)} sentences"
            )
        
        elif NLTK_AVAILABLE:
            # Use NLTK as fallback
            sentences = sent_tokenize(text)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
            logger.debug(f"Used NLTK for sentence splitting: {len(sentences)} sentences")
            
        else:
            # Regex fallback (least accurate but always available)
            sentences = re.split(r"(?<=[.!?])\s+", text)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
            logger.debug(
                f"Used regex for sentence splitting: {len(sentences)} sentences"
            )

        return sentences

    def _create_meaningful_chunks(
        self, sentences: List[str], max_chunk_length: int = 400
    ) -> List[str]:
        """Create chunks that preserve sentence boundaries."""
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) > max_chunk_length and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _generate_qa_from_chunk(self, chunk: str) -> List[Dict[str, str]]:
        """Generate Q&A pairs from a text chunk with improved question quality."""
        qa_pairs = []
        
        # Get meaningful sentences from the chunk
        sentences = self._split_into_sentences(chunk)[:5]  # Process first 5 sentences
        
        for sentence in sentences:
            if len(sentence.strip()) < 30:  # Skip very short sentences
                continue
                
            try:
                # Try multiple question generation approaches
                questions = self._generate_multiple_questions(sentence, chunk)
                
                for question in questions:
                    # Validate question quality before processing
                    if not self._is_valid_question(question):
                        continue
                    
                    # Get answer using the Q&A model
                    qa_result = self.qa_pipeline(question=question, context=chunk)
                    answer = qa_result['answer'].strip()
                    confidence = qa_result['score']
                    
                    # Higher quality thresholds
                    if (confidence > 0.3 and 
                        len(answer) > 3 and 
                        len(answer) < 100 and
                        answer.lower() not in question.lower()):
                        
                        qa_pairs.append({
                            'question': question,
                            'answer': answer,
                            'confidence': round(confidence, 3),
                            'source_sentence': sentence[:100] + "..." if len(sentence) > 100 else sentence
                        })
                        
                        # Limit questions per chunk to avoid redundancy
                        if len(qa_pairs) >= 2:
                            break
                            
            except Exception as e:
                logger.debug(f"Error generating Q&A for sentence: {e}")
                continue
                
        return qa_pairs
    
    def _generate_multiple_questions(self, sentence: str, context: str) -> List[str]:
        """Generate multiple question candidates and return the best ones."""
        questions = []
        
        if self.qg_pipeline:
            # Try different T5 prompts for better question generation
            prompts = [
                f"answer: {self._extract_key_info(sentence)} context: {sentence}",
                f"generate question: {sentence}",
                f"question: {sentence}"
            ]
            
            for prompt in prompts:
                try:
                    result = self.qg_pipeline(prompt, max_length=50, num_return_sequences=1, 
                                            temperature=0.7, do_sample=True)
                    if result:
                        question = self._clean_question(result[0]['generated_text'])
                        if question and question not in questions:
                            questions.append(question)
                except:
                    continue
        
        # Add rule-based questions as alternatives
        rule_based_questions = self._generate_smart_rule_based_questions(sentence, context)
        questions.extend(rule_based_questions)
        
        return questions[:3]  # Return top 3 question candidates
    
    def _extract_key_info(self, sentence: str) -> str:
        """Extract the most likely answer span from a sentence."""
        # Look for named entities (capitalized words/phrases)
        words = sentence.split()
        
        # Find potential entities
        entities = []
        current_entity = []
        
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word)
            if clean_word and clean_word[0].isupper() and len(clean_word) > 2:
                current_entity.append(word)
            else:
                if current_entity:
                    entities.append(' '.join(current_entity))
                    current_entity = []
        
        if current_entity:
            entities.append(' '.join(current_entity))
        
        # Return the first good entity or fallback
        if entities:
            return entities[0]
        
        # Fallback: extract numbers, dates, or quoted text
        numbers = re.findall(r'\d{4}|\d+%|\$\d+', sentence)
        if numbers:
            return numbers[0]
        
        # Last resort: return first few words
        return ' '.join(words[:3])
    
    def _generate_smart_rule_based_questions(self, sentence: str, context: str) -> List[str]:
        """Generate high-quality rule-based questions."""
        questions = []
        sentence_lower = sentence.lower()
        
        # Extract key information
        entities = self._extract_entities(sentence)
        
        # Pattern-based question generation
        if entities:
            main_entity = entities[0]
            
            # What questions
            if any(word in sentence_lower for word in ['is', 'was', 'are', 'were']):
                questions.append(f"What is {main_entity}?")
            
            # Who questions  
            if any(word in sentence_lower for word in ['person', 'character', 'author', 'creator', 'actor']):
                questions.append(f"Who is {main_entity}?")
            
            # When questions
            date_match = re.search(r'\b(19|20)\d{2}\b', sentence)
            if date_match:
                questions.append(f"When was {main_entity} released?")
            
            # Where questions
            if any(word in sentence_lower for word in ['country', 'city', 'place', 'location']):
                questions.append(f"Where is {main_entity} located?")
        
        # Content-specific patterns
        if 'also known as' in sentence_lower or 'called' in sentence_lower:
            questions.append("What is this also known as?")
        
        if 'written by' in sentence_lower or 'created by' in sentence_lower:
            questions.append("Who created this work?")
        
        if 'published' in sentence_lower or 'released' in sentence_lower:
            questions.append("When was this published?")
            
        return questions[:2]  # Return best 2 rule-based questions
    
    def _extract_entities(self, sentence: str) -> List[str]:
        """Extract named entities from sentence."""
        # Simple entity extraction - look for capitalized phrases
        words = sentence.split()
        entities = []
        current_entity = []
        
        for word in words:
            # Clean word and check if it starts with capital
            clean_word = re.sub(r'[^\w]', '', word)
            if clean_word and clean_word[0].isupper() and len(clean_word) > 2:
                current_entity.append(clean_word)
            else:
                if len(current_entity) >= 1:
                    entities.append(' '.join(current_entity))
                current_entity = []
        
        if current_entity:
            entities.append(' '.join(current_entity))
        
        return entities
    
    def _is_valid_question(self, question: str) -> bool:
        """Validate if a generated question makes sense."""
        if not question or len(question) < 10:
            return False
            
        # Must end with question mark
        if not question.endswith('?'):
            return False
        
        # Must start with question word or be structured properly
        question_words = ['what', 'who', 'when', 'where', 'why', 'how', 'which', 'is', 'are', 'was', 'were', 'do', 'does', 'did', 'can', 'could', 'will', 'would']
        first_word = question.split()[0].lower()
        
        if first_word not in question_words:
            return False
        
        # Avoid questions that are too repetitive or malformed
        words = question.lower().split()
        if len(set(words)) < len(words) * 0.7:  # Too many repeated words
            return False
        
        # Avoid questions with malformed patterns
        bad_patterns = [
            r'\w+\s+\1',  # Repeated words like "Igris Igris"
            r'^\w+\s*\?',  # Single word questions
            r'\s{2,}',  # Multiple spaces
            r'[^\w\s\?].*[^\w\s\?].*[^\w\s\?]'  # Too much punctuation
        ]
    
    def _generate_question_rule_based(self, sentence: str) -> str:
        """Generate questions using rule-based approach as fallback."""
        sentence = sentence.strip()
        
        # Simple rule-based question generation patterns
        question_patterns = [
            ("is", f"What is mentioned about"),
            ("are", f"What are"),
            ("was", f"What was"),
            ("were", f"What were"),
            ("has", f"What has"),
            ("have", f"What have"),
            ("can", f"What can"),
            ("will", f"What will"),
            ("does", f"What does"),
            ("did", f"What did")
        ]
        
        # Extract key entities (simple approach - look for capitalized words)
        words = sentence.split()
        entities = [word for word in words if word[0].isupper() and len(word) > 2]
        
        if entities:
            entity = entities[0]
            # Try different question types
            if any(word in sentence.lower() for word in ['when', 'time', 'year', 'date']):
                return f"When did {entity} occur?"
            elif any(word in sentence.lower() for word in ['where', 'place', 'location']):
                return f"Where is {entity} located?"
            elif any(word in sentence.lower() for word in ['who', 'person', 'people']):
                return f"Who is associated with {entity}?"
            elif any(word in sentence.lower() for word in ['how', 'method', 'way']):
                return f"How does {entity} work?"
            else:
                return f"What is {entity}?"
        else:
            # Generic questions for sentences without clear entities
            if len(sentence) > 50:
                return "What is the main point of this information?"
            else:
                return "What does this describe?"
    
    def _clean_question(self, question: str) -> str:
        """Clean up generated questions more thoroughly."""
        if not question:
            return ""
            
        # Remove common prefixes/suffixes from question generation
        question = re.sub(r'^(question:|q:|answer:|a:)\s*', '', question, flags=re.IGNORECASE)
        question = re.sub(r'\s*(answer:|a:|context:).*$', '', question, flags=re.IGNORECASE)

class WebScraper:
    def __init__(self, headers: Optional[Dict[str, str]] = None):
        """Initialize web scraper with optional custom headers."""
        self.headers = headers or {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    
    def scrape_page(self, url: str) -> Optional[str]:
        """
        Scrapes the text content from a given URL with better error handling.
        """
        try:
            logger.info(f"Scraping: {url}")
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove unwanted elements
            for tag in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                tag.decompose()
            
            # Try to find main content areas first
            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content')
            
            if main_content:
                text = ' '.join(main_content.stripped_strings)
            else:
                text = ' '.join(soup.stripped_strings)
            
            logger.info(f"Extracted {len(text)} characters")
            return text
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error scraping the page: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return None

def save_qa_pairs_to_file(qa_pairs: List[Dict[str, str]], filename: str = "qa_pairs.txt"):
    """Save Q&A pairs to a text file."""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Generated Q&A Pairs\n")
        f.write("=" * 50 + "\n\n")
        
        for i, pair in enumerate(qa_pairs, 1):
            f.write(f"Pair {i}\n")
            f.write(f"Question: {pair['question']}\n")
            f.write(f"Answer: {pair['answer']}\n")
            if 'confidence' in pair:
                f.write(f"Confidence: {pair['confidence']}\n")
            f.write("-" * 30 + "\n\n")
    
    logger.info(f"Q&A pairs saved to {filename}")

class WebScraper:
    def __init__(self, headers: Optional[Dict[str, str]] = None):
        """Initialize web scraper with optional custom headers."""
        self.headers = headers or {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    
    def scrape_page(self, url: str) -> Optional[str]:
        """
        Scrapes the text content from a given URL with better error handling.
        """
        try:
            logger.info(f"Scraping: {url}")
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove unwanted elements
            for tag in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                tag.decompose()
            
            # Try to find main content areas first
            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content')
            
            if main_content:
                text = ' '.join(main_content.stripped_strings)
            else:
                text = ' '.join(soup.stripped_strings)
            
            logger.info(f"Extracted {len(text)} characters")
            return text
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error scraping the page: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return None

def save_qa_pairs_to_file(qa_pairs: List[Dict[str, str]], filename: str = "qa_pairs.txt"):
    """Save Q&A pairs to a text file."""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Generated Q&A Pairs\n")
        f.write("=" * 50 + "\n\n")
        
        for i, pair in enumerate(qa_pairs, 1):
            f.write(f"Pair {i}\n")
            f.write(f"Question: {pair['question']}\n")
            f.write(f"Answer: {pair['answer']}\n")
            if 'confidence' in pair:
                f.write(f"Confidence: {pair['confidence']}\n")
            f.write("-" * 30 + "\n\n")
    
    logger.info(f"Q&A pairs saved to {filename}")


def save_scraped_text_to_file(text, url):
    """Save the scraped text to text file"""
    file_name = url.split("/")[-1]
    with open(file_name, "w", encoding="utf-8") as f:
        f.write(f"Scrapped Data from: {url}\n")
        f.write(text)

    logger.info(f"Scrapped Text Written to {file_name}")



# --- Example Usage ---
if __name__ == "__main__":
    # URLs to test
    test_urls = [
        "https://en.wikipedia.org/wiki/Solo_Leveling",
    ]

    scraper = WebScraper()
    qa_gen = QAGenerator()

    for url in test_urls:
        print(f"\n{'='*60}")
        print(f"Processing: {url}")
        print("=" * 60)

        # Scrape the page
        scraped_text = scraper.scrape_page(url)

        if not scraped_text:
            print("Failed to scrape content. Skipping...")
            continue

        save_scraped_text_to_file(scraped_text, url)

        # Generate Q&A pairs
        qa_pairs = qa_gen.generate_qa_from_text(scraped_text, max_pairs=50)

        if qa_pairs:
            print(f"\nGenerated {len(qa_pairs)} Q&A pairs:")
            print("-" * 40)

            for i, pair in enumerate(qa_pairs, 1):
                print(f"\nQ{i}: {pair['question']}")
                print(f"A{i}: {pair['answer']}")
                if "confidence" in pair:
                    print(f"Confidence: {pair['confidence']}")
                print()

            # Save to file
            filename = f"qa_pairs_{url.split('/')[-1]}.txt"
            save_qa_pairs_to_file(qa_pairs, filename)

        else:
            print("Could not generate any Q&A pairs from this content.")

        print("\n" + "=" * 60)

    print("\nProcessing complete!")
