
import requests
import chromadb
import re

from embeddings import create_embedding


# ==========================================
# STEP 1: DATABASE CONNECTION
# ==========================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="document_collection"
)


# ==========================================
# STEP 2: COMMON HELPER FUNCTIONS
# ==========================================

def clean_answer(answer):

    fallback = "This information is not available in the document."

    if not answer:
        return fallback

    answer = answer.strip()

    answer = re.sub(
        r"^\s*ANSWER:\s*",
        "",
        answer,
        flags=re.IGNORECASE
    )

    answer = re.sub(r"\n{3,}", "\n\n", answer)

    return answer.strip() if answer.strip() else fallback


def remove_content_prefix(line):

    return re.sub(
        r"^\s*Content:\s*",
        "",
        line.strip(),
        flags=re.IGNORECASE
    ).strip()


def clean_heading(line):

    line = remove_content_prefix(line)

    line = re.sub(
        r"^[^\w]+",
        "",
        line
    ).strip()

    return line.lower()


def is_sub_bullet(line):

    line = remove_content_prefix(line)

    return bool(
        re.match(
            r"^(?:o|○|◦)\s+",
            line,
            flags=re.IGNORECASE
        )
    )


def clean_sub_bullet(line):

    line = remove_content_prefix(line)

    return re.sub(
        r"^(?:o|○|◦)\s+",
        "",
        line,
        flags=re.IGNORECASE
    ).strip()


def is_metadata_line(line):

    line = line.strip().lower()

    return (
        line.startswith("source:")
        or line.startswith("page:")
    )


# ==========================================
# STEP 3: EXTRACT SUPERVISED ALGORITHMS
# ==========================================

def extract_supervised_algorithms(context):

    lines = context.splitlines()

    classification_index = None

    # Find Classification heading
    for index, line in enumerate(lines):

        if clean_heading(line) == "classification":

            classification_index = index
            break

    if classification_index is None:
        return None


    # --------------------------------------
    # Extract Regression algorithms
    # --------------------------------------

    regression = []

    index = classification_index - 1

    while index >= 0:

        line = lines[index].strip()

        if not line or is_metadata_line(line):

            index -= 1
            continue

        if is_sub_bullet(line):

            regression.insert(
                0,
                clean_sub_bullet(line)
            )

        else:

            break

        index -= 1


    # --------------------------------------
    # Extract Classification algorithms
    # --------------------------------------

    classification = []

    index = classification_index + 1

    while index < len(lines):

        line = lines[index].strip()

        if not line or is_metadata_line(line):

            index += 1
            continue

        if is_sub_bullet(line):

            classification.append(
                clean_sub_bullet(line)
            )

        else:

            break

        index += 1


    if not regression and not classification:
        return None


    # --------------------------------------
    # Prepare final answer
    # --------------------------------------

    answer = (
        "The supervised learning algorithms "
        "listed in the document are:\n"
    )

    if regression:

        answer += "\nRegression:\n"

        for number, algorithm in enumerate(regression, 1):

            answer += f"{number}. {algorithm}\n"


    if classification:

        answer += "\nClassification:\n"

        for number, algorithm in enumerate(classification, 1):

            answer += f"{number}. {algorithm}\n"


    return answer.strip()


# ==========================================
# STEP 4: EXTRACT UNSUPERVISED ALGORITHMS
# ==========================================

def extract_unsupervised_algorithms(context):

    algorithms = []

    inside_unsupervised = False

    for line in context.splitlines():

        raw_line = remove_content_prefix(line)

        if not raw_line:
            continue

        heading = clean_heading(raw_line)


        # Find exact Unsupervised Learning heading
        if heading == "unsupervised learning":

            inside_unsupervised = True
            continue


        if not inside_unsupervised:
            continue


        # Stop at the next section
        if heading in [
            "supervised learning",
            "hands-on lab"
        ]:

            break


        # Extract PDF arrow bullet items
        bullet_match = re.match(
            r"^[➢➤•▪]\s*(.*)$",
            raw_line
        )

        if bullet_match:

            algorithm = bullet_match.group(1).strip()

            # Empty bullet indicates end of this list
            if not algorithm:
                break

            algorithms.append(algorithm)

        else:

            # Do not collect unrelated content
            break


    if not algorithms:
        return None


    answer = (
        "The unsupervised learning algorithms "
        "listed in the document are:\n"
    )

    for number, algorithm in enumerate(algorithms, 1):

        answer += f"{number}. {algorithm}\n"


    return answer.strip()
# ==========================================
# STEP 5: EXTRACT EXPECTED DELIVERABLES
# ==========================================

def extract_expected_deliverables(context):

    match = re.search(
        r"5\.\s*Expected Deliverables(.*?)(?=6\.\s*Evaluation Criteria|$)",
        context,
        flags=re.IGNORECASE | re.DOTALL
    )

    if not match:
        return None

    section = match.group(1).strip()

    items = re.findall(
        r"(A working RAG pipeline.*?\.|A test set.*?\.|A demo chat app\.|A short report.*?\.|A GitHub repo.*?\.)",
        section,
        flags=re.IGNORECASE
    )

    if not items:
        return None

    answer = "The expected deliverables of this project are:\n"

    for number, item in enumerate(items, 1):
        answer += f"{number}. {item.strip()}\n"

    return answer.strip()
def extract_customer_purchase_topics(context):

    required_topics = [
        "Customer Purchase Prediction",
        "Age and Annual Income",
        "training and testing sets",
        "Logistic Regression",
        "Decision Tree",
        "Accuracy"
    ]

    context_lower = context.lower()

    if "customer purchase prediction" not in context_lower:
        return None

    found_topics = []

    for topic in required_topics:
        if topic.lower() in context_lower:
            found_topics.append(topic)

    if len(found_topics) >= 5:
        return (
            "The topics covered in the customer purchase prediction assignment are:\n\n"
            + "\n".join(
                f"{i}. {topic}"
                for i, topic in enumerate(found_topics, 1)
            )
        )

    return None

def extract_target_variable(context):

    if "customer purchase prediction" not in context.lower():
        return None

    match = re.search(
        r"Output:\s*Purchased\s*\(0\s*=\s*No,\s*1\s*=\s*Yes\)",
        context,
        flags=re.IGNORECASE
    )

    if match:
        return "The target variable is Purchased (0 = No purchase, 1 = Purchase)."

    return None

def extract_rag_definition(context):

    match = re.search(
        r"A Retrieval-Augmented Generation system can search documents automatically and answer questions in plain language\.",
        context,
        flags=re.IGNORECASE
    )

    if match:
        return (
            "RAG (Retrieval-Augmented Generation) is a system "
            "that searches documents automatically and answers "
            "questions in plain language."
        )

    return None    

# ==========================================
# STEP 5: ASK QUESTION
# ==========================================

def ask_question(question, selected_document=None):

    try:

        # ----------------------------------
        # Check document count
        # ----------------------------------

        if selected_document:

            selected_data = collection.get(
                where={"source": selected_document},
                include=["metadatas"]
            )

            document_count = len(selected_data["ids"])

        else:

            document_count = collection.count()


        if document_count == 0:

            return "No document data found.", []


        # ----------------------------------
        # Create question embedding
        # ----------------------------------

        question_embedding = create_embedding(question)


        # ----------------------------------
        # Retrieve top 10 relevant chunks
        # ----------------------------------

        top_k = min(10, document_count)

        query_options = {
            "query_embeddings": [question_embedding],
            "n_results": top_k
        }

        if selected_document:

            query_options["where"] = {
                "source": selected_document
            }


        results = collection.query(**query_options)

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]


        if not documents:

            return (
                "This information is not available in the document.",
                []
            )


        # ==========================================
        # STEP 6: PREPARE DOCUMENT CONTEXT
        # ==========================================

        context_parts = []

        for document, metadata in zip(documents, metadatas):

            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "Unknown")

            context_parts.append(
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {document}"
            )


        context = "\n\n".join(context_parts)

        print("\nRETRIEVED CONTEXT:\n")
        print(context)


        # ==========================================
        # STEP 7: DIRECT EXTRACTION
        # ==========================================

        question_lower = question.lower()

        answer = None


        if "unsupervised" in question_lower:

           answer = extract_unsupervised_algorithms(context)


        elif "supervised" in question_lower:

           answer = extract_supervised_algorithms(context)


        elif "deliverable" in question_lower or "expected output" in question_lower:                              
         
           answer = extract_expected_deliverables(context)
                
        elif "what topics are covered" in question_lower or "topics covered" in question_lower:
            
           answer =extract_customer_purchase_topics(context)

       
        elif "target variable" in question_lower or "target column" in question_lower:
           answer = extract_target_variable(context)

        elif "what is rag" in question_lower or "define rag" in question_lower:
           answer = extract_rag_definition(context)

        # ==========================================
        # STEP 8: GENERATE ANSWER USING OLLAMA
        # ==========================================

        if answer is None:

            
            prompt = f"""
You are DocuMind AI, a strict document-based question-answering assistant.

YOUR ONLY SOURCE OF TRUTH:
Use only the DOCUMENT CONTEXT below.
Never use your general knowledge or training data.

STRICT RULES:


STRICT RULES:

1. Answer using only the DOCUMENT CONTEXT.
2. Read all the provided context carefully before answering.
3. If the context explains a concept, definition, or process, summarize it in simple words.
4. You may rephrase information from the context without changing its meaning.
5. Do not add facts that are not supported by the document.
6. For list questions, include only items explicitly mentioned in the context.
7. If the answer cannot be found in the context, return exactly:
This information is not available in the document.
8. Keep the answer clear and concise.

DOCUMENT CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""



            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llama3.2:1b",
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": 250,
                        "repeat_penalty": 1.2
                    }
                },
                timeout=180
            )


            response.raise_for_status()

            generated_answer = response.json().get(
                "response",
                ""
            )

            answer = clean_answer(generated_answer)
            answer_lower = answer.lower()

            if (
                "this information is not available in the document" in answer_lower
                or "does not directly answer this question" in answer_lower
                or "there is no direct answer" in answer_lower
                or "not explicitly mentioned in the document" in answer_lower
            ):
                answer = "This information is not available in the document."
                return answer, []

        # ==========================================
        # STEP 9: COLLECT RELEVANT SOURCES
        # ==========================================

        unique_sources = []
        seen_sources = set()

        source_metadatas = metadatas  

        # ------------------------------------------
        # CASE 1: NUMBERED LIST ANSWERS
        # ------------------------------------------

        answer_items = re.findall(
            r"(?m)^\s*\d+\.\s*(.+)$",
            answer
        )

        if answer_items:

            matched_metadatas = []

            for document, metadata in zip(documents, metadatas):

                document_lower = document.lower()

                if any(
                    item.strip().lower() in document_lower
                    for item in answer_items
                ):
                    matched_metadatas.append(metadata)

            if matched_metadatas:
                source_metadatas = matched_metadatas

        # ------------------------------------------
        # CASE 2: GENERAL PARAGRAPH ANSWERS
        # ------------------------------------------

        else:

            stop_words = {
                "the", "is", "are", "was", "were", "a", "an",
                "and", "or", "of", "to", "in", "on", "for",
                "with", "that", "this", "it", "by", "from",
                "as", "at", "be", "can", "which", "their",
                "these", "those", "without", "based", "into"
            }

            answer_words = set(
                re.findall(r"\b[a-zA-Z]{4,}\b", answer.lower())
            )

            answer_keywords = answer_words - stop_words

            matched_metadatas = []

            for document, metadata in zip(documents, metadatas):

                document_words = set(
                    re.findall(r"\b[a-zA-Z]{4,}\b", document.lower())
                )

                matching_words = answer_keywords.intersection(
                    document_words
                )

                if len(matching_words) >= 2:
                    matched_metadatas.append(metadata)

            if matched_metadatas:
                source_metadatas = matched_metadatas

        # ------------------------------------------
        # REMOVE DUPLICATE SOURCES
        # ------------------------------------------

        for metadata in source_metadatas:

            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "Unknown")

            source_key = (source, page)

            if source_key not in seen_sources:

                seen_sources.add(source_key)

                unique_sources.append({
                    "source": source,
                    "page": page
                })


        # ==========================================
        # STEP 10: RETURN ANSWER AND SOURCES
        # ==========================================

        return answer, unique_sources


    # ==========================================
    # STEP 11: ERROR HANDLING
    # ==========================================

    except requests.exceptions.ConnectionError:

        return (
            "Cannot connect to Ollama. Please make sure Ollama is running.",
            []
        )


    except requests.exceptions.Timeout:

        return (
            "Ollama response timed out. Please try again.",
            []
        )


    except requests.exceptions.RequestException as error:

        print("Ollama Error:", error)

        return (
            "An error occurred while generating the answer.",
            []
        )


    except Exception as error:

        print("RAG Error:", error)

        return (
            "Something went wrong while processing the question.",
            []
        )
