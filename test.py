"""
Gemma 3 Sentiment Analysis Test Script
Uses Google's Gemma 3 model for sentiment analysis testing
"""

from transformers import pipeline
import torch

print("Initializing Gemma 3 model for sentiment analysis...")
print(" Note: This will download the model (first time ~50GB). Using smaller 4B model for faster testing.\n")


pipe = pipeline(
    "text-generation",
    model="google/gemma-3-4b-it",
    device="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu",
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
)

print(f"✓ Model loaded successfully on device: {pipe.device}\n")

def analyze_sentiment_gemma(text):
    """
    Analyze sentiment of a given text using Gemma 3
    
    Args:
        text: The text to analyze
        
    Returns:
        Dictionary with sentiment analysis results
    """
    messages = [
        {
            "role": "system",
            "content": "You are a financial sentiment analysis expert. Analyze the sentiment of text and provide a score from -10 (very negative) to +10 (very positive). Return ONLY a JSON object with 'sentiment' (Positive/Negative/Neutral), 'score' (number), and 'reason' (brief explanation)."
        },
        {
            "role": "user",
            "content": f"Analyze the sentiment of this text:\n\n{text}"
        }
    ]
    
    try:
        output = pipe(
            messages,
            max_new_tokens=200,
            do_sample=False,
            temperature=0.1
        )
        
        result = output[0]["generated_text"][-1]["content"]
        return result
        
    except Exception as e:
        return f"Error: {e}"


def test_sentiment_analysis():
    """
    Test the Gemma model with various sample sentences
    """
    test_sentences = [
        "NVIDIA's stock surged 15% after announcing record-breaking AI chip sales!",
        "The company reported disappointing earnings and missed revenue targets significantly.",
        "NVIDIA announced a new GPU architecture today.",
        "Massive layoffs expected as the company struggles with declining market share.",
        "AI demand continues to drive unprecedented growth in data center revenue.",
        "Regulatory investigation launched into potential antitrust violations.",
        "Strong quarterly results beat analyst expectations across all segments.",
    ]
    
    print("="*70)
    print("GEMMA 3 SENTIMENT ANALYSIS TEST")
    print("="*70)
    print()
    
    for i, sentence in enumerate(test_sentences, 1):
        print(f"\nTest {i}:")
        print(f"Text: {sentence}")
        print("-" * 70)
        
        result = analyze_sentiment_gemma(sentence)
        print(f"Analysis:\n{result}")
        print("=" * 70)


if __name__ == "__main__":
    # Run the test
    print("\nStarting Sentiment Analysis Tests...\n")
    
    try:
        test_sentiment_analysis()
        
        print("\nAll tests completed!")
        print("\nCustom Test:")
        print("Try your own sentence:")
        custom_text = input("> ")
        
        if custom_text.strip():
            print("\nAnalyzing...\n")
            result = analyze_sentiment_gemma(custom_text)
            print(f"Result:\n{result}")
            
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        print("\nTip: Make sure you have transformers and torch installed:")
        print("   pip install transformers torch accelerate")
