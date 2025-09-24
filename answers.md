# Part C – Reasoning Answers

**1. If you only had 200 labeled replies, how would you improve the model without collecting thousands more?**  
I would fine-tune a pretrained transformer like DistilBERT (transfer learning) since it already encodes general language patterns. I’d also use data augmentation (paraphrasing, synonym swaps) and semi-supervised methods like pseudo-labeling to leverage unlabeled replies.

**2. How would you ensure your reply classifier doesn’t produce biased or unsafe outputs in production?**  
I’d audit training data to remove biased content, apply filters for sensitive replies, and monitor outputs with human review on flagged low-confidence cases. Retraining regularly with curated data and logging predictions ensures accountability and safer performance.

**3. Suppose you want to generate personalized cold email openers using an LLM. What prompt design strategies would you use to keep outputs relevant and non-generic?**  
I’d provide structured context (recipient role, company, one key fact), few-shot examples of good openers, and constrain length/tone. Clear instructions like “make it friendly, under 30 words, include the company name” keep outputs relevant and non-generic.
