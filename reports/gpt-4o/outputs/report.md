
# Automated Interpretability Report: Attention Heads

**Generated:** 2025-11-12 19:13:38  
**Model:** gpt2  
**Total Heads Analyzed:** 144  
**Total Clusters:** 29

---

## Summary

This report presents automated interpretability analysis of attention heads in gpt2.
The analysis follows the methodology from OpenAI's neuron explainer work, adapted for attention mechanisms.

**Pipeline:**
1. Sampled 1000 text windows from wikitext
2. Instrumented gpt2 using TransformerLens to cache attention head activations
3. Selected top-200 salient events per head based on value output norms
4. Generated explanations using gpt-4o for 144 heads
5. Scored explanations via simulation on positive/negative test cases
6. Clustered explanations using HDBSCAN and sentence embeddings
7. Generated canonical labels for 29 clusters

**Key Statistics:**
- Mean simulation score: 0.607
- Median simulation score: 0.487
- Heads with positive score (>0.5): 71

---

## Top Clusters by Size

### Cluster 8: Temporal expressions and historical dates

**Coverage:** 17 heads  
**Agreement:** 0.950  
**Specificity:** 0.800

**Sample Heads:** [[9, 8], [10, 0], [9, 1], [7, 11], [11, 4]]

**Representative Explanations:**

- Layer 9, Head 8: This head focuses on temporal expressions, particularly specific dates and years, within historical or significant event contexts.

- Layer 10, Head 0: This head focuses on temporal expressions and significant historical dates within broader contexts.

- Layer 9, Head 1: This head focuses on temporal expressions, particularly dates and time-related terms, indicating chronological sequences or events.

---

### Cluster 13: Numerical quantities and measurement expressions

**Coverage:** 14 heads  
**Agreement:** 0.898  
**Specificity:** 0.800

**Sample Heads:** [[11, 3], [11, 9], [9, 6], [7, 2], [9, 7]]

**Representative Explanations:**

- Layer 11, Head 3: This head focuses on numerical quantities and temporal expressions indicating rankings, speeds, dates, or durations.

- Layer 11, Head 9: This head focuses on numerical expressions and quantities, particularly large numbers and financial figures.

- Layer 9, Head 6: This head focuses on numerical quantities, especially large numbers and financial figures, within various contexts.


---

### Cluster 9: Temporal expressions and numerical quantities

**Coverage:** 8 heads  
**Agreement:** 0.956  
**Specificity:** 0.800

**Sample Heads:** [[10, 5], [9, 9], [10, 2], [6, 1], [10, 4]]

**Representative Explanations:**

- Layer 10, Head 5: This head focuses on temporal expressions and numerical quantities, often in contexts indicating duration, dates, or measurements.

- Layer 9, Head 9: This head focuses on numerical expressions and temporal references, often related to dates, quantities, or identifiers.

- Layer 10, Head 2: This head focuses on temporal expressions and numerical quantities within contexts, often related to events or schedules.


---

### Cluster 12: Temporal expressions and named entities

**Coverage:** 7 heads  
**Agreement:** 0.910  
**Specificity:** 0.800

**Sample Heads:** [[10, 10], [8, 11], [10, 8], [5, 9], [4, 4]]

**Representative Explanations:**

- Layer 10, Head 10: This head focuses on temporal expressions, particularly those indicating historical periods or dates in parentheses.

- Layer 8, Head 11: This head focuses on named entities and temporal expressions, particularly within technical or formal contexts.

- Layer 10, Head 8: This head focuses on temporal expressions and quoted speech, attending to times, dates, and quoted dialogue.


---

### Cluster 2: Beginning-of-sequence and context initiation

**Coverage:** 6 heads  
**Agreement:** 0.924  
**Specificity:** 0.750

**Sample Heads:** [[11, 8], [1, 3], [0, 11], [0, 9], [1, 8]]

**Representative Explanations:**

- Layer 11, Head 8: This head focuses on the beginning-of-sequence token, indicating the start of new or distinct content sections.

- Layer 1, Head 3: This head focuses on the beginning of texts, often attending to introductory or contextualizing elements like titles or initial phrases.

- Layer 0, Head 11: This head focuses on the beginning of text segments, indicating new topics or contexts.


---

### Cluster 3: Conjunctions and prepositions indicating relationships

**Coverage:** 6 heads  
**Agreement:** 0.950  
**Specificity:** 0.800

**Sample Heads:** [[8, 1], [7, 7], [6, 0], [8, 9], [5, 4]]

**Representative Explanations:**

- Layer 8, Head 1: This head focuses on conjunctions and prepositions indicating relationships or transitions between clauses or concepts.

- Layer 7, Head 7: This head focuses on conjunctions and prepositions that introduce or connect related concepts or clauses.

- Layer 6, Head 0: This head focuses on conjunctions and prepositions linking named entities or significant nouns, highlighting relationships and transitions.


---

### Cluster 4: Punctuation and temporal expressions in sentences

**Coverage:** 5 heads  
**Agreement:** 0.944  
**Specificity:** 0.667

**Sample Heads:** [[11, 0], [5, 5], [8, 2], [4, 2], [3, 10]]

**Representative Explanations:**

- Layer 11, Head 0: This head focuses on temporal expressions and punctuation indicating the end of statements or clauses.

- Layer 5, Head 5: This head focuses on punctuation and delimiters that separate clauses or phrases, indicating shifts in narrative or context.

- Layer 8, Head 2: This head focuses on punctuation and delimiters that signal the end of clauses or sentences, indicating structural boundaries.


---

### Cluster 6: Named entities in historical and significant contexts

**Coverage:** 5 heads  
**Agreement:** 0.952  
**Specificity:** 0.714

**Sample Heads:** [[10, 7], [11, 1], [7, 1], [11, 2], [0, 7]]

**Representative Explanations:**

- Layer 10, Head 7: This head focuses on named entities, particularly people and organizations, often in contexts of roles or associations.

- Layer 11, Head 1: This head focuses on named entities, particularly people and titles, within contexts of familial or historical significance.

- Layer 7, Head 1: This head focuses on named entities, particularly locations and people, often in legal or historical contexts.


---

### Cluster 7: Semantic content of proper nouns and titles

**Coverage:** 4 heads  
**Agreement:** 0.947  
**Specificity:** 0.714

**Sample Heads:** [[6, 9], [11, 6], [2, 2], [2, 11]]

**Representative Explanations:**

- Layer 6, Head 9: This head focuses on the semantic content of named entities, particularly proper nouns and titles within sentences.

- Layer 11, Head 6: This head focuses on the semantic content of proper nouns, particularly names of people, attending to their components.

- Layer 2, Head 2: This head focuses on the semantic role of proper nouns, particularly names and titles, within a sentence.


---

### Cluster 20: Comparative and ordinal expressions

**Coverage:** 4 heads  
**Agreement:** 0.917  
**Specificity:** 0.750

**Sample Heads:** [[9, 3], [7, 0], [4, 1], [3, 2]]

**Representative Explanations:**

- Layer 9, Head 3: This head focuses on comparative and quantitative expressions, often attending to numbers and modifiers indicating magnitude or degree.

- Layer 7, Head 0: This head focuses on comparative and ordinal expressions indicating sequence, ranking, or quantity relationships.

- Layer 4, Head 1: This head focuses on ordinal indicators and comparative expressions marking sequences or exceptions.


---

### Cluster 11: Introductions and definitions in formal contexts

**Coverage:** 3 heads  
**Agreement:** 0.922  
**Specificity:** 0.667

**Sample Heads:** [[10, 1], [1, 10], [5, 11]]

**Representative Explanations:**

- Layer 10, Head 1: This head focuses on tokens that are part of incomplete or ambiguous semantic constructs, often involving technical or specialized terms.

- Layer 1, Head 10: This head focuses on the initial tokens of sentences that introduce scholarly or formal discourse contexts.

- Layer 5, Head 11: This head focuses on tokens indicating the start or definition of a concept, often marked by punctuation or introductory terms.


---

### Cluster 5: Punctuation and delimiters in structured text

**Coverage:** 3 heads  
**Agreement:** 0.947  
**Specificity:** 0.667

**Sample Heads:** [[9, 11], [4, 8], [1, 1]]

**Representative Explanations:**

- Layer 9, Head 11: This head focuses on punctuation and delimiters that segment or highlight named entities, quotes, and lists in text.

- Layer 4, Head 8: This head focuses on punctuation and delimiters that indicate boundaries or transitions in quoted or bracketed text.

- Layer 1, Head 1: This head focuses on punctuation and delimiters within quoted or bracketed expressions, often in technical or formal contexts.


---

### Cluster 1: Causal and explanatory conjunctions and connectors

**Coverage:** 3 heads  
**Agreement:** 0.952  
**Specificity:** 0.667

**Sample Heads:** [[10, 9], [6, 11], [3, 9]]

**Representative Explanations:**

- Layer 10, Head 9: This head focuses on causal and explanatory conjunctions indicating reasons or purposes, such as 'so as' and 'due to'.

- Layer 6, Head 11: This head focuses on causal or explanatory connectors indicating relationships, such as 'in turn', 'such', and 'as'.

- Layer 3, Head 9: This head focuses on causal or explanatory relationships, attending to words that indicate reasons, causes, or conditions.


---

### Cluster 14: Achievement-related action verbs and processes

**Coverage:** 3 heads  
**Agreement:** 0.933  
**Specificity:** 0.800

**Sample Heads:** [[10, 11], [5, 7], [1, 6]]

**Representative Explanations:**

- Layer 10, Head 11: This head focuses on action verbs related to setting records, filling roles, and temporal markers like years.

- Layer 5, Head 7: This head focuses on verbs indicating induction or aim, highlighting actions related to achievements or objectives.

- Layer 1, Head 6: This head focuses on verbs indicating actions or processes, often related to prioritization, indemnification, or conducting activities.


---

### Cluster 15: Named entities and titles in professional contexts

**Coverage:** 3 heads  
**Agreement:** 0.921  
**Specificity:** 0.714

**Sample Heads:** [[9, 0], [10, 6], [3, 0]]

**Representative Explanations:**

- Layer 9, Head 0: This head focuses on named entities and specific awards or accolades, highlighting their significance in context.

- Layer 10, Head 6: This head focuses on titles and roles of individuals, particularly in political or organizational contexts.

- Layer 3, Head 0: This head focuses on named entities, particularly surnames of authors or researchers, indicating attribution or authorship in scientific contexts.


---

### Cluster 10: Technical numerical quantities and measurements

**Coverage:** 3 heads  
**Agreement:** 0.983  
**Specificity:** 0.800

**Sample Heads:** [[5, 1], [7, 6], [6, 10]]

**Representative Explanations:**

- Layer 5, Head 1: This head focuses on numerical expressions and quantities, often within technical or measurement contexts.

- Layer 7, Head 6: This head focuses on numerical quantities and measurements, often in technical or comparative contexts.

- Layer 6, Head 10: This head focuses on numerical quantities and measurements, particularly within technical or structured data contexts.


---

### Cluster 22: Alternatives and coordinating conjunctions

**Coverage:** 3 heads  
**Agreement:** 0.937  
**Specificity:** 0.750

**Sample Heads:** [[8, 5], [2, 3], [4, 6]]

**Representative Explanations:**

- Layer 8, Head 5: This head focuses on tokens introducing alternatives or conditions, such as 'either', 'or', and 'but'.

- Layer 2, Head 3: This head focuses on coordinating conjunctions indicating alternatives or choices, such as 'either' and 'neither'.

- Layer 4, Head 6: This head focuses on conjunctions and coordinating phrases indicating alternatives or additions, such as 'or', 'and', and 'too'.


---

### Cluster 24: Lists, sequences, and connecting punctuation

**Coverage:** 3 heads  
**Agreement:** 0.935  
**Specificity:** 0.800

**Sample Heads:** [[5, 8], [1, 11], [8, 0]]

**Representative Explanations:**

- Layer 5, Head 8: This head focuses on linking elements in lists or sequences, often attending to conjunctions or delimiters connecting related items.

- Layer 1, Head 11: This head focuses on delimiter tokens, particularly quotation marks and commas, within lists or sequences of named entities or items.

- Layer 8, Head 0: This head focuses on enumerations and lists, particularly attending to conjunctions and punctuation that separate items.


---

### Cluster 0: Transitions and structural boundaries

**Coverage:** 2 heads  
**Agreement:** 0.951  
**Specificity:** 0.750

**Sample Heads:** [[11, 11], [0, 10]]

**Representative Explanations:**

- Layer 11, Head 11: This head focuses on tokens indicating transitions or separations, such as conjunctions, delimiters, and punctuation in complex or enumerative contexts.

- Layer 0, Head 10: This head focuses on repeated tokens, especially delimiters and technical terms, indicating structural or thematic boundaries.


---

### Cluster 16: Relative clauses and conditional statements

**Coverage:** 2 heads  
**Agreement:** 0.948  
**Specificity:** 0.800

**Sample Heads:** [[8, 4], [7, 9]]

**Representative Explanations:**

- Layer 8, Head 4: This head focuses on relative clauses introduced by 'which', indicating additional information about a preceding noun or noun phrase.

- Layer 7, Head 9: This head focuses on tokens introducing relative clauses or conditional statements, indicating relationships or conditions.


---


## Top Scoring Explanations


### Layer 9, Head 0 (Score: 8.785)

**Explanation:** This head focuses on named entities and specific awards or accolades, highlighting their significance in context.

**Positive Examples:**

- `In 2021, the Nobel Prize in Literature was awarded to Abdulrazak Gurnah for his uncompromising work.`

- `The Grammy for Best New Artist was given to Olivia Rodrigo, marking a significant milestone in her career.`

- `At the Oscars, the Best Picture award went to 'Nomadland', directed by Chloé Zhao.`


**Negative Examples:**

- `The cat sat on the mat, looking out the window at the birds.`

- `She enjoys reading books and sipping tea on rainy afternoons.`

- `The weather today is sunny with a slight breeze, perfect for a walk.`


**Simulation Results:**
- Positive activations: mean=3.028, std=0.280
- Negative activations: mean=1.003, std=0.167
- Standardized difference: 8.785

---

### Layer 0, Head 11 (Score: 8.144)

**Explanation:** This head focuses on the beginning of text segments, indicating new topics or contexts.

**Positive Examples:**

- `<|endoftext|> The history of computing began long before modern computers.`

- `<|endoftext|> In 2023, climate change remains a pressing global issue.`

- `<|endoftext|> Shakespeare's influence on English literature is profound.`


**Negative Examples:**

- `The cat sat on the mat.`

- `In the middle of the night, the phone rang.`

- `She loves reading books about history.`


**Simulation Results:**
- Positive activations: mean=2.147, std=0.037
- Negative activations: mean=1.893, std=0.025
- Standardized difference: 8.144

---

### Layer 1, Head 11 (Score: 6.765)

**Explanation:** This head focuses on delimiter tokens, particularly quotation marks and commas, within lists or sequences of named entities or items.

**Positive Examples:**

- `The conference featured speakers like 'Dr. Smith', 'Prof. Johnson', and 'Dr. Lee'.`

- `Famous authors include 'J.K. Rowling', 'George R.R. Martin', and 'Tolkien'.`

- `The menu offers 'pasta', 'salad', 'soup', and 'dessert'.`


**Negative Examples:**

- `The cat sat on the mat.`

- `She enjoys reading novels and hiking in the mountains.`

- `The weather today is sunny with a chance of rain.`


**Simulation Results:**
- Positive activations: mean=3.552, std=0.176
- Negative activations: mean=2.696, std=0.032
- Standardized difference: 6.765

---

### Layer 10, Head 6 (Score: 6.238)

**Explanation:** This head focuses on titles and roles of individuals, particularly in political or organizational contexts.

**Positive Examples:**

- `The Nobel Prize-winning physicist Richard Feynman was known for his work in quantum mechanics.`

- `Former President Barack Obama delivered a keynote speech at the climate summit.`

- `CEO of Tesla, Elon Musk, announced the new electric vehicle model.`


**Negative Examples:**

- `The cat sat on the mat, enjoying the warm sunlight streaming through the window.`

- `The recipe calls for two cups of flour, one cup of sugar, and a pinch of salt.`

- `A beautiful sunset painted the sky with hues of orange and pink.`


**Simulation Results:**
- Positive activations: mean=2.396, std=0.173
- Negative activations: mean=1.248, std=0.194
- Standardized difference: 6.238

---

### Layer 8, Head 2 (Score: 4.659)

**Explanation:** This head focuses on punctuation and delimiters that signal the end of clauses or sentences, indicating structural boundaries.

**Positive Examples:**

- `The meeting was adjourned; everyone left the room.`

- `She said, 'I'll be there soon.'`

- `After the storm, the sky cleared, and the sun shone brightly.`


**Negative Examples:**

- `The cat sat on the mat`

- `He went to the store to buy milk and bread`

- `Running fast, she reached the finish line`


**Simulation Results:**
- Positive activations: mean=2.551, std=0.348
- Negative activations: mean=1.235, std=0.197
- Standardized difference: 4.659

---

### Layer 11, Head 5 (Score: 3.885)

**Explanation:** This head focuses on causal and explanatory phrases, often introduced by 'How' or similar discourse markers.

**Positive Examples:**

- `The project failed due to unforeseen circumstances. How can we prevent this in the future?`

- `She excelled in her role because of her dedication. How did she maintain such consistency?`

- `The economy is recovering slowly. How does this impact small businesses?`


**Negative Examples:**

- `The cat sat on the mat.`

- `He enjoys reading books in his free time.`

- `The weather is nice today.`


**Simulation Results:**
- Positive activations: mean=3.447, std=0.440
- Negative activations: mean=2.097, std=0.218
- Standardized difference: 3.885

---

### Layer 9, Head 8 (Score: 3.824)

**Explanation:** This head focuses on temporal expressions, particularly specific dates and years, within historical or significant event contexts.

**Positive Examples:**

- `The signing of the Declaration of Independence on July 4, 1776, marked a pivotal moment in history.`

- `On December 7, 1941, the attack on Pearl Harbor led the United States into World War II.`

- `The moon landing on July 20, 1969, was a monumental achievement in space exploration.`


**Negative Examples:**

- `The cat sat on the mat, purring contentedly as the sun set.`

- `She enjoys reading novels and sipping tea on rainy afternoons.`

- `The recipe calls for two cups of flour and a teaspoon of salt.`


**Simulation Results:**
- Positive activations: mean=4.043, std=1.054
- Negative activations: mean=1.137, std=0.211
- Standardized difference: 3.824

---

### Layer 1, Head 8 (Score: 3.567)

**Explanation:** This head focuses on the beginning-of-sequence token, indicating the start of new semantic content or context.

**Positive Examples:**

- `<|endoftext|> The quick brown fox jumps over the lazy dog.`

- `<|endoftext|> In 2023, technological advancements have reshaped industries worldwide.`

- `<|endoftext|> Once upon a time, in a land far away, there lived a wise old king.`


**Negative Examples:**

- `The quick brown fox jumps over the lazy dog.`

- `In 2023, technological advancements have reshaped industries worldwide.`

- `Once upon a time, in a land far away, there lived a wise old king.`


**Simulation Results:**
- Positive activations: mean=1.860, std=0.033
- Negative activations: mean=1.760, std=0.021
- Standardized difference: 3.567

---

### Layer 0, Head 1 (Score: 3.544)

**Explanation:** This head focuses on named entities and specific temporal expressions, such as historical figures, organizations, and precise dates.

**Positive Examples:**

- `In 1776, George Washington led the Continental Army to victory.`

- `The Eiffel Tower, completed in 1889, is a global cultural icon of France.`

- `NASA's Apollo 11 mission in 1969 marked the first human landing on the Moon.`


**Negative Examples:**

- `The cat sat on the mat.`

- `She enjoys reading books on a rainy day.`

- `The weather today is sunny with a slight breeze.`


**Simulation Results:**
- Positive activations: mean=1.914, std=0.020
- Negative activations: mean=1.830, std=0.027
- Standardized difference: 3.544

---

### Layer 11, Head 6 (Score: 3.282)

**Explanation:** This head focuses on the semantic content of proper nouns, particularly names of people, attending to their components.

**Positive Examples:**

- `The famous scientist Albert Einstein revolutionized physics with his theory of relativity.`

- `In the novel, the protagonist Elizabeth Bennet navigates societal expectations and personal growth.`

- `The artist Vincent van Gogh is known for his expressive use of color and bold brushwork.`


**Negative Examples:**

- `The cat sat on the mat, enjoying the warm sunlight streaming through the window.`

- `A gentle breeze rustled the leaves, creating a soothing sound in the quiet park.`

- `The recipe calls for two cups of flour, one cup of sugar, and a pinch of salt.`


**Simulation Results:**
- Positive activations: mean=3.365, std=0.745
- Negative activations: mean=1.570, std=0.209
- Standardized difference: 3.282

---


## Methodology

This analysis uses automated interpretability techniques to understand attention head behavior:

1. **Data Collection:** Text samples from diverse sources (WikiText, StackExchange) known to elicit consistent attention patterns.

2. **Activation Capture:** TransformerLens hooks capture value output norms and attention patterns for each head at each position.

3. **Event Selection:** For each head, we select the top-K positions with highest value output norms, along with context and attention targets.

4. **Explanation Generation:** Using OpenAI's API, we generate natural language explanations based on observed patterns, along with positive/negative test cases.

5. **Simulation Scoring:** We run test cases through the model and measure activation differences:
   - sim_score = (mean_positive - mean_negative) / pooled_std

6. **Clustering:** Explanations are embedded using sentence-transformers and clustered with HDBSCAN to identify common behaviors.

7. **Canonical Labeling:** Each cluster receives a concise canonical label summarizing the shared behavior.

### References

- OpenAI's "Language models can explain neurons in language models" ([link](https://openai.com/index/language-models-can-explain-neurons-in-language-models/))
- OpenAI automated-interpretability repository ([link](https://github.com/openai/automated-interpretability))
- TransformerLens documentation ([link](https://transformerlensorg.github.io/TransformerLens/))
- HDBSCAN clustering ([link](https://hdbscan.readthedocs.io/))

---

## Limitations

- Explanations are generated by language models and may not always accurately describe head behavior
- Simulation scores measure correlation, not causation
- Test cases may not cover all aspects of head behavior
- Clustering may miss nuanced differences between similar heads
- Analysis limited to 144 most active heads

---

*Report generated by autointerp_heads pipeline*