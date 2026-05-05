from enhanced_detoxify import EnhancedDetoxify

# Test Hindi negation
model = EnhancedDetoxify(model_type="unbiased", device="cpu")

# Test negated version
text_neg = "tu pagal nahi hai"
result_neg = model.analyze_comment(text_neg)
has_neg = model._has_negation_near_toxic(text_neg)
print("Negated version:")
print("Input:", result_neg['input_text'])
print("Translated:", result_neg['translated_text'])
print("Has negation near toxic:", has_neg)
print("Toxicity Probability:", result_neg['toxicity_probability'])
print("Is Toxic:", result_neg['is_toxic'])
print("Severity Score:", result_neg['severity_score_0_to_100'])
print()

# Test positive version
text_pos = "tu pagal hai"
result_pos = model.analyze_comment(text_pos)
has_neg_pos = model._has_negation_near_toxic(text_pos)
print("Positive version:")
print("Input:", result_pos['input_text'])
print("Translated:", result_pos['translated_text'])
print("Has negation near toxic:", has_neg_pos)
print("Toxicity Probability:", result_pos['toxicity_probability'])
print("Is Toxic:", result_pos['is_toxic'])
print("Severity Score:", result_pos['severity_score_0_to_100'])