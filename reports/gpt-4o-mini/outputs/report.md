
# Automated Interpretability Report: Attention Heads

**Generated:** 2025-11-12 18:32:48  
**Model:** gpt2  
**Total Heads Analyzed:** 144  
**Total Clusters:** 21

---

## Summary

This report presents automated interpretability analysis of attention heads in gpt2.
The analysis follows the methodology from OpenAI's neuron explainer work, adapted for attention mechanisms.

**Pipeline:**
1. Sampled 1000 text windows from wikitext
2. Instrumented gpt2 using TransformerLens to cache attention head activations
3. Selected top-200 salient events per head based on value output norms
4. Generated explanations using gpt-4o-mini for 144 heads
5. Scored explanations via simulation on positive/negative test cases
6. Clustered explanations using HDBSCAN and sentence embeddings
7. Generated canonical labels for 21 clusters

**Key Statistics:**
- Mean simulation score: 0.314
- Median simulation score: 0.289
- Heads with positive score (>0.5): 64

---

## Top Clusters by Size


### Cluster 11: Named entities, quantities, and significant actions

**Coverage:** 26 heads  
**Agreement:** 0.900  
**Specificity:** 0.833

**Sample Heads:** [[10, 7], [10, 5], [9, 0], [11, 10], [7, 4]]

**Representative Explanations:**

- Layer 10, Head 7: This attention head focuses on named entities, particularly people and quantities, indicating a role in identifying key subjects and metrics.

- Layer 10, Head 5: This head focuses on attending to quantities, temporal expressions, and named entities, indicating a preference for factual and numerical content.

- Layer 9, Head 0: This attention head focuses on named entities and significant nouns, particularly those related to actions and awards, serving as key thematic indicators.


---

### Cluster 13: Quantities, numerical expressions, and temporal indicators

**Coverage:** 11 heads  
**Agreement:** 0.908  
**Specificity:** 0.833

**Sample Heads:** [[11, 3], [8, 8], [9, 7], [9, 3], [11, 4]]

**Representative Explanations:**

- Layer 11, Head 3: This head focuses on numerical quantities, temporal expressions, and technical terms, often serving as indicators of significant events or metrics.

- Layer 8, Head 8: This attention head focuses on quantities and numerical expressions, often attending to numerical values and their contextual modifiers.

- Layer 9, Head 7: This head focuses on quantities and numerical expressions, particularly in contexts involving comparisons or outcomes.


---

### Cluster 3: Action verbs and causal relationships

**Coverage:** 11 heads  
**Agreement:** 0.953  
**Specificity:** 0.800

**Sample Heads:** [[10, 11], [11, 5], [5, 7], [7, 9], [6, 11]]

**Representative Explanations:**

- Layer 10, Head 11: This attention head focuses on action verbs and temporal expressions, particularly in contexts involving records, appointments, and adaptations.

- Layer 11, Head 5: This attention head focuses on action verbs and causal relationships, particularly in contexts involving trades and organizational decisions.

- Layer 5, Head 7: This attention head focuses on action verbs and their associated subjects, particularly in contexts of induction or aims.


---

### Cluster 8: Named entities, technical terms, and contextual relationships

**Coverage:** 9 heads  
**Agreement:** 0.956  
**Specificity:** 0.857

**Sample Heads:** [[11, 11], [10, 1], [8, 2], [4, 3], [5, 9]]

**Representative Explanations:**

- Layer 11, Head 11: This attention head focuses on named entities, quantities, and technical terms, often attending to their contextual relationships and roles in sentences.

- Layer 10, Head 1: This attention head focuses on technical terms and entities, particularly those indicating definitions or causal relationships.

- Layer 8, Head 2: This attention head focuses on technical terms and entities, particularly in contexts involving actions, definitions, and causal relationships.


---

### Cluster 12: Temporal expressions and numerical quantities

**Coverage:** 9 heads  
**Agreement:** 0.934  
**Specificity:** 0.800

**Sample Heads:** [[10, 10], [10, 3], [7, 8], [8, 3], [5, 6]]

**Representative Explanations:**

- Layer 10, Head 10: This attention head focuses on temporal expressions and historical contexts, particularly dates and periods relevant to the discussed events.

- Layer 10, Head 3: This attention head focuses on temporal expressions and quantities, indicating a strong semantic role in time-related contexts.

- Layer 7, Head 8: This attention head focuses on key temporal expressions and decision-related terms, highlighting important contextual deadlines and choices.


---

### Cluster 15: Relationships and connections in complex structures

**Coverage:** 7 heads  
**Agreement:** 0.897  
**Specificity:** 0.667

**Sample Heads:** [[8, 4], [8, 10], [8, 5], [2, 3], [3, 8]]

**Representative Explanations:**

- Layer 8, Head 4: This attention head focuses on relative clauses, specifically the token 'which', indicating connections to preceding named entities or topics.

- Layer 8, Head 10: This attention head focuses on comparative and sequential indicators, particularly terms that denote relationships between entities or actions.

- Layer 8, Head 5: This attention head focuses on conjunctions and delimiters that indicate alternatives or lists, often in complex sentence structures.


---

### Cluster 7: Numerical quantities and temporal expressions

**Coverage:** 7 heads  
**Agreement:** 0.966  
**Specificity:** 0.800

**Sample Heads:** [[9, 9], [9, 1], [6, 1], [7, 7], [5, 0]]

**Representative Explanations:**

- Layer 9, Head 9: This attention head focuses on numerical quantities, temporal expressions, and named entities, indicating a preference for specific factual content.

- Layer 9, Head 1: This attention head focuses on temporal expressions and numerical quantities, indicating a pattern of attending to dates and related numerical data.

- Layer 6, Head 1: This attention head focuses on temporal expressions and numerical quantities, often attending to dates and significant figures in context.


---

### Cluster 9: Named entities and temporal expressions

**Coverage:** 6 heads  
**Agreement:** 0.969  
**Specificity:** 0.800

**Sample Heads:** [[9, 8], [11, 1], [6, 0], [6, 5], [3, 10]]

**Representative Explanations:**

- Layer 9, Head 8: This attention head focuses on named entities, particularly dates and proper nouns, indicating significant temporal and contextual references.

- Layer 11, Head 1: This attention head focuses on named entities and temporal expressions, indicating relationships between subjects and their actions or events.

- Layer 6, Head 0: This attention head focuses on named entities and temporal expressions, indicating relationships and contextual relevance in narratives.


---

### Cluster 14: Named entities and temporal expressions

**Coverage:** 6 heads  
**Agreement:** 0.931  
**Specificity:** 0.800

**Sample Heads:** [[10, 0], [8, 11], [5, 10], [1, 5], [3, 4]]

**Representative Explanations:**

- Layer 10, Head 0: This attention head focuses on named entities, particularly dates and organizations, indicating a strong emphasis on temporal and entity recognition.

- Layer 8, Head 11: This head focuses on named entities, particularly organizations and temporal expressions, indicating a semantic emphasis on specific subjects and timeframes.

- Layer 5, Head 10: This head focuses on named entities, particularly dates and locations, emphasizing their role in contextualizing events and actions.


---

### Cluster 6: Numerical quantities and technical terminology

**Coverage:** 5 heads  
**Agreement:** 0.970  
**Specificity:** 0.800

**Sample Heads:** [[5, 1], [11, 9], [6, 8], [2, 10], [1, 4]]

**Representative Explanations:**

- Layer 5, Head 1: This head focuses on numerical quantities and technical terms, often attending to specific measurements and related contextual details.

- Layer 11, Head 9: This head focuses on attending to numerical quantities and technical terms, particularly in contexts involving actions or events.

- Layer 6, Head 8: This head focuses on technical terms and quantities, particularly numerical values and measurements, often in scientific or statistical contexts.


---

### Cluster 19: Temporal expressions and relational quantities

**Coverage:** 5 heads  
**Agreement:** 0.918  
**Specificity:** 0.800

**Sample Heads:** [[7, 0], [5, 2], [4, 1], [2, 4], [4, 6]]

**Representative Explanations:**

- Layer 7, Head 0: This head focuses on attending to quantities, temporal expressions, and comparative phrases that indicate relationships or sequences.

- Layer 5, Head 2: This head primarily focuses on temporal expressions and causal relationships, highlighting key transitions in narratives or arguments.

- Layer 4, Head 1: This head focuses on quantifiers and modifiers indicating sequences or conditions, particularly in temporal contexts.


---

### Cluster 0: Thematic introductions and initial topic indicators

**Coverage:** 4 heads  
**Agreement:** 0.958  
**Specificity:** 0.833

**Sample Heads:** [[11, 8], [0, 11], [0, 9], [1, 8]]

**Representative Explanations:**

- Layer 11, Head 8: This attention head focuses on the initial token of contexts, indicating a pattern of initiating new semantic topics or entities.

- Layer 0, Head 11: This head focuses on the initial context, particularly the first token, indicating a thematic introduction to the content.

- Layer 0, Head 9: This attention head focuses on the initial token of contexts, indicating a strong emphasis on topic indicators or thematic introductions.


---

### Cluster 16: Named entities and technical terminology

**Coverage:** 4 heads  
**Agreement:** 0.928  
**Specificity:** 0.800

**Sample Heads:** [[7, 10], [1, 11], [1, 7], [0, 10]]

**Representative Explanations:**

- Layer 7, Head 10: This attention head focuses on technical terms and named entities, particularly in scientific and esoteric contexts, indicating a preference for specialized vocabulary.

- Layer 1, Head 11: This head focuses on attending to named entities, particularly individuals and organizations, as well as technical terms related to mycology.

- Layer 1, Head 7: This head focuses on named entities and technical terms, particularly in sports contexts, serving as key subjects and topics in the discourse.


---

### Cluster 4: Named entities, temporal expressions, and quantities

**Coverage:** 4 heads  
**Agreement:** 0.964  
**Specificity:** 0.833

**Sample Heads:** [[10, 2], [8, 1], [10, 8], [7, 3]]

**Representative Explanations:**

- Layer 10, Head 2: This head focuses on temporal expressions, quantities, and named entities, indicating a pattern of attending to specific details and events.

- Layer 8, Head 1: This head focuses on temporal expressions, quantities, and named entities, often attending to their contextual relationships and roles.

- Layer 10, Head 8: This head primarily focuses on named entities and temporal expressions, indicating a strong interest in actions and events involving specific subjects.


---

### Cluster 5: Technical terms and numerical quantities

**Coverage:** 4 heads  
**Agreement:** 0.970  
**Specificity:** 0.800

**Sample Heads:** [[7, 2], [4, 7], [7, 6], [6, 10]]

**Representative Explanations:**

- Layer 7, Head 2: This attention head focuses on technical terms, quantities, and numerical expressions, often serving as indicators of measurement or specification.

- Layer 4, Head 7: This attention head focuses on technical terms, quantities, and numerical data, often attending to specific digits and units of measurement.

- Layer 7, Head 6: This attention head focuses on numerical quantities and technical terms, often related to measurements and specifications in various contexts.


---

### Cluster 18: Technical terms, quantities, and causal relationships

**Coverage:** 4 heads  
**Agreement:** 0.927  
**Specificity:** 0.833

**Sample Heads:** [[8, 7], [5, 8], [3, 7], [4, 2]]

**Representative Explanations:**

- Layer 8, Head 7: This attention head focuses on technical terms, quantities, and numerical expressions, often serving as supporting details in descriptive contexts.

- Layer 5, Head 8: This head focuses on attending to technical terms, quantities, and causal relationships within complex sentences.

- Layer 3, Head 7: This attention head focuses on quantitative and spatial expressions, particularly measurements and locations, indicating a preference for technical and descriptive content.


---

### Cluster 2: Delimiters and contextual framing in dialogue

**Coverage:** 3 heads  
**Agreement:** 0.963  
**Specificity:** 0.667

**Sample Heads:** [[9, 11], [4, 8], [1, 1]]

**Representative Explanations:**

- Layer 9, Head 11: This attention head focuses on delimiters and quotes surrounding named entities and significant thematic content, indicating a role in contextual framing.

- Layer 4, Head 8: This attention head focuses on delimiters and quote marks, indicating a tendency to track dialogue and contextual shifts in text.

- Layer 1, Head 1: This attention head primarily focuses on delimiters and named entities, particularly in contexts involving quotes and specific references.


---

### Cluster 1: Modifiers and contextual qualifiers

**Coverage:** 3 heads  
**Agreement:** 0.956  
**Specificity:** 0.750

**Sample Heads:** [[4, 5], [3, 11], [3, 2]]

**Representative Explanations:**

- Layer 4, Head 5: This attention head focuses on key modifiers, particularly adjectives that specify conditions or qualities relevant to the main topics discussed.

- Layer 3, Head 11: This attention head focuses on modifiers and topic indicators, particularly attending to words like 'Former' and 'whole' that establish context.

- Layer 3, Head 2: This attention head focuses on modifiers and contextual qualifiers, particularly words like 'such' and 'as' that enhance descriptions.


---

### Cluster 20: Action verbs and auxiliary linking phrases

**Coverage:** 3 heads  
**Agreement:** 0.933  
**Specificity:** 0.833

**Sample Heads:** [[5, 4], [2, 5], [0, 4]]

**Representative Explanations:**

- Layer 5, Head 4: This attention head focuses on auxiliary verbs and linking phrases that connect subjects to their predicates, indicating ongoing actions or states.

- Layer 2, Head 5: This attention head focuses on action verbs and modifiers that indicate conditions or relationships, enhancing the semantic richness of the context.

- Layer 0, Head 4: This attention head focuses on action verbs, particularly those indicating equivalence or comparison, such as 'equate' in semantic contexts.


---

### Cluster 10: Temporal expressions and significant events

**Coverage:** 3 heads  
**Agreement:** 0.984  
**Specificity:** 0.800

**Sample Heads:** [[2, 9], [0, 6], [2, 7]]

**Representative Explanations:**

- Layer 2, Head 9: This attention head focuses on temporal expressions and named entities, particularly years and significant events or actions associated with them.

- Layer 0, Head 6: This attention head focuses on temporal expressions, particularly years, and their contextual relationships within events or achievements.

- Layer 2, Head 7: This attention head focuses on temporal expressions, particularly years, indicating significant events or periods in contexts.


---


## Top Scoring Explanations


### Layer 10, Head 3 (Score: 6.856)

**Explanation:** This attention head focuses on temporal expressions and quantities, indicating a strong semantic role in time-related contexts.

**Positive Examples:**

- `The event occurred on January 5, 2020, marking a significant moment in history.`

- `She saved $200 last month for her upcoming vacation in April.`

- `The project deadline is set for March 15, which is crucial for our timeline.`


**Negative Examples:**

- `The cat sat on the mat, enjoying the warm sunlight.`

- `He loves to play soccer with his friends every weekend.`

- `The book was fascinating, filled with intriguing characters and plots.`


**Simulation Results:**
- Positive activations: mean=2.579, std=0.145
- Negative activations: mean=1.807, std=0.065
- Standardized difference: 6.856

---

### Layer 10, Head 1 (Score: 4.608)

**Explanation:** This attention head focuses on technical terms and entities, particularly those indicating definitions or causal relationships.

**Positive Examples:**

- `The theory of relativity, proposed by Einstein, revolutionized our understanding of time and space.`

- `According to the latest research, climate change is primarily driven by human activities such as burning fossil fuels.`

- `In ancient mythology, gods like Zeus were often blamed for natural disasters and human misfortunes.`


**Negative Examples:**

- `The cat sat on the mat and looked around curiously.`

- `She enjoys reading novels and watching movies during her free time.`

- `The weather today is sunny with a chance of rain later in the evening.`


**Simulation Results:**
- Positive activations: mean=3.175, std=0.507
- Negative activations: mean=1.456, std=0.147
- Standardized difference: 4.608

---

### Layer 1, Head 1 (Score: 4.464)

**Explanation:** This attention head primarily focuses on delimiters and named entities, particularly in contexts involving quotes and specific references.

**Positive Examples:**

- `In 2020, the famous actor Tom Hanks said, 'I love acting!' during an interview.`

- `The report highlighted that NASA's Perseverance rover landed on Mars, marking a significant achievement.`

- `She expressed her feelings, stating, 'I am excited about the upcoming event!' while discussing her plans.`


**Negative Examples:**

- `The quick brown fox jumps over the lazy dog without any hesitation.`

- `He ran swiftly through the park, enjoying the beautiful weather.`

- `The cake was delicious and everyone at the party loved it.`


**Simulation Results:**
- Positive activations: mean=2.355, std=0.030
- Negative activations: mean=2.190, std=0.043
- Standardized difference: 4.464

---

### Layer 5, Head 1 (Score: 4.317)

**Explanation:** This head focuses on numerical quantities and technical terms, often attending to specific measurements and related contextual details.

**Positive Examples:**

- `The aircraft flew at an altitude of 5000 feet, reaching speeds of 250 knots.`

- `The recipe calls for 200 grams of flour and 100 milliliters of water.`

- `In 2020, the population of the city was approximately 1.5 million.`


**Negative Examples:**

- `She loves to read novels and explore new genres.`

- `The dog barked loudly at the stranger passing by.`

- `He felt a sense of joy when he received the award.`


**Simulation Results:**
- Positive activations: mean=1.905, std=0.001
- Negative activations: mean=1.899, std=0.001
- Standardized difference: 4.317

---

### Layer 7, Head 8 (Score: 4.052)

**Explanation:** This attention head focuses on key temporal expressions and decision-related terms, highlighting important contextual deadlines and choices.

**Positive Examples:**

- `The project deadline is set for next Friday, which is crucial for our planning.`

- `After the deadline was extended, the committee made a significant decision regarding funding.`

- `With the deadline approaching, the team must finalize their proposals to avoid delays.`


**Negative Examples:**

- `The weather today is sunny and warm, perfect for a picnic.`

- `She enjoys reading novels and exploring new genres in literature.`

- `The cat slept peacefully on the windowsill, enjoying the afternoon sun.`


**Simulation Results:**
- Positive activations: mean=2.118, std=0.325
- Negative activations: mean=1.158, std=0.081
- Standardized difference: 4.052

---

### Layer 7, Head 9 (Score: 3.654)

**Explanation:** This attention head focuses on action verbs and their associated subjects or objects, indicating causal relationships and thematic connections.

**Positive Examples:**

- `The committee **decided** to implement new policies that **would** improve efficiency.`

- `Scientists **discovered** a new species that **could** change our understanding of evolution.`

- `The artist **expresses** deep emotions through her **vibrant** and **thought-provoking** paintings.`


**Negative Examples:**

- `The weather was **nice** yesterday.`

- `He **went** to the store and bought some groceries.`

- `The book **contains** various chapters on different topics.`


**Simulation Results:**
- Positive activations: mean=0.894, std=0.040
- Negative activations: mean=0.772, std=0.025
- Standardized difference: 3.654

---

### Layer 5, Head 3 (Score: 3.614)

**Explanation:** This attention head focuses on examples, definitions, and complex relationships, particularly attending to topic indicators and supporting details.

**Positive Examples:**

- `The novel illustrates complex relationships between characters, for example, the rivalry between the protagonist and antagonist.`

- `In biology, a cell is defined as the basic unit of life; for instance, red blood cells transport oxygen.`

- `The report highlights several key factors, such as economic growth and employment rates, that influence national development.`


**Negative Examples:**

- `The cat sat on the mat, enjoying the warm sunbeam streaming through the window.`

- `She quickly finished her homework before heading out to meet her friends at the park.`

- `The weather today is sunny with a chance of rain later in the evening.`


**Simulation Results:**
- Positive activations: mean=2.330, std=0.115
- Negative activations: mean=1.931, std=0.105
- Standardized difference: 3.614

---

### Layer 1, Head 2 (Score: 3.584)

**Explanation:** This attention head focuses on named entities, particularly people, and their relationships within a context of lists or sequences.

**Positive Examples:**

- `Janina, Teodor, Leon, and Zuzanna Ginczanka are all prominent figures in Polish literature.`

- `The conference featured speakers like Jan, Teodor, and Leon discussing their latest works.`

- `Zuzanna Ginczanka, Leon, and Janina are key figures in the cultural history of Poland.`


**Negative Examples:**

- `The weather was sunny and warm, perfect for a picnic in the park.`

- `I enjoy reading books about science and technology advancements.`

- `The cat chased the mouse around the living room.`


**Simulation Results:**
- Positive activations: mean=2.409, std=0.145
- Negative activations: mean=1.994, std=0.077
- Standardized difference: 3.584

---

### Layer 11, Head 3 (Score: 3.572)

**Explanation:** This head focuses on numerical quantities, temporal expressions, and technical terms, often serving as indicators of significant events or metrics.

**Positive Examples:**

- `The 2023 World Series will feature teams with 100 wins each, showcasing a historic matchup.`

- `On July 4, 1776, the Declaration of Independence was signed, marking a pivotal moment in history.`

- `The experiment achieved a maximum temperature of 150 degrees Celsius, exceeding previous records.`


**Negative Examples:**

- `The cat sat on the mat, enjoying the warm sun streaming through the window.`

- `She loves to read novels, especially those set in fantastical worlds filled with magic.`

- `After a long day, he decided to relax and watch his favorite movie.`


**Simulation Results:**
- Positive activations: mean=4.037, std=0.183
- Negative activations: mean=2.784, std=0.461
- Standardized difference: 3.572

---

### Layer 0, Head 1 (Score: 3.329)

**Explanation:** This attention head focuses on named entities and quantities, particularly proper nouns and numerical values in historical contexts.

**Positive Examples:**

- `In 1776, George Washington led the Continental Army to victory at the Battle of Trenton.`

- `The population of New York City reached 8.6 million in 2019.`

- `On July 20, 1969, Neil Armstrong became the first person to walk on the moon.`


**Negative Examples:**

- `The quick brown fox jumps over the lazy dog.`

- `She felt happy and content after finishing her book.`

- `The weather today is sunny with a chance of rain.`


**Simulation Results:**
- Positive activations: mean=1.918, std=0.024
- Negative activations: mean=1.861, std=0.005
- Standardized difference: 3.329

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