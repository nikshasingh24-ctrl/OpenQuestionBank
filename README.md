# openQuestionBank

**An intelligent question extraction system for educational PDFs.**

openQuestionBank is an experimental document-processing project that explores the extraction and structuring of questions from educational textbooks in PDF format.

The project aims to transform unstructured textbook content into organized, retrievable question collections while preserving the relationship between questions and their associated visual elements, including figures, tables, and captions.

## Motivation

Finding practice questions for a particular topic often involves manually navigating textbooks, searching through chapters, and identifying relevant exercises.

Most PDF extraction approaches focus on retrieving text, but educational textbooks contain more complex structures: numbered questions, nested subparts, exercise sections, diagrams, tables, and mathematical content.

openQuestionBank explores how these structures can be identified and preserved during automated question extraction.

## Current Approach

The project investigates a multi-stage document-processing pipeline:

1. **PDF Processing** – Extract textual and visual content from educational PDFs.
2. **Layout Analysis** – Identify structural elements such as paragraphs, headings, figures, and tables.
3. **Question Boundary Detection** – Detect question beginnings, exercise sections, and nested subparts.
4. **Visual Content Association** – Identify figures, tables, and captions associated with extracted questions.
5. **Structural Classification** – Classify extracted document blocks without discarding potentially relevant content.

## Experiments

The project has been tested on educational textbooks, including a Computer Organization with MIPS textbook.

One of the experiments involved analyzing a 395-page textbook.

### Preliminary results

| Component | Result |
|---|---:|
| Detected questions | 260 |
| Exercise sections | 48 |
| Nested subparts | 285 |
| Question text blocks | 1,688 |
| Visual content blocks | 2,088 |
| Caption blocks | 27 |
| Unclassified blocks | 0 |

These are intermediate experimental results from the document-processing pipeline, not final extraction accuracy measurements.

## Technologies

- Python
- PyMuPDF
- Document layout analysis
- Computer vision
- Natural language processing

## Project Status

**Under development.**

Current work focuses on improving the generalizability of question detection, handling complex textbook layouts, and preserving relationships between textual and visual content.

## Future Work

- Improve question boundary detection across different textbook formats.
- Develop more robust handling of mathematical expressions and equations.
- Improve association between questions, figures, tables, and captions.
- Investigate retrieval methods for structured question collections.
- Evaluate extraction quality across different educational documents.

## Research Direction

The broader objective is to investigate how document understanding techniques can be used to convert complex educational documents into structured and searchable learning resources.
