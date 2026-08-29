"""
ASL Alphabet Class Labels and Metadata
Defines the class index mapping and descriptive metadata for American Sign Language recognition.
"""

# 29 Classes corresponding to the ASL Alphabet dataset (alphabetical order as processed by Keras)
ASL_CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'del', 'nothing', 'space'
]

# Descriptive metadata for each class label
CLASS_DESCRIPTIONS = {
    'A': 'Fist with thumb resting alongside the index finger.',
    'B': 'Open hand with fingers together, thumb tucked across the palm.',
    'C': 'Curved fingers forming the shape of the letter C.',
    'D': 'Index finger pointed up, other fingers forming a circle with thumb.',
    'E': 'Fingers curled inward touching the thumb.',
    'F': 'Index finger and thumb touching to form a circle, other fingers extended.',
    'G': 'Index finger and thumb pointing horizontally parallel to each other.',
    'H': 'Index and middle fingers extended horizontally together.',
    'I': 'Pinky finger extended upright, other fingers folded.',
    'J': 'Pinky finger extended, tracing the shape of a J in the air.',
    'K': 'Index finger pointing up, middle finger angled forward, thumb touching middle finger.',
    'L': 'Index finger pointing up and thumb extended sideways forming an L shape.',
    'M': 'Thumb tucked under index, middle, and ring fingers.',
    'N': 'Thumb tucked under index and middle fingers.',
    'O': 'All fingers curved to touch the thumb, forming an O shape.',
    'P': 'Similar to letter K but with hand angled downwards.',
    'Q': 'Index finger and thumb pointed downwards parallel to each other.',
    'R': 'Index and middle fingers crossed.',
    'S': 'Fist with thumb folded over index and middle fingers.',
    'T': 'Thumb tucked under index finger only.',
    'U': 'Index and middle fingers extended straight up together.',
    'V': 'Index and middle fingers extended up forming a V (peace sign).',
    'W': 'Index, middle, and ring fingers extended up forming a W shape.',
    'X': 'Index finger hooked into a curve, other fingers folded.',
    'Y': 'Thumb and pinky extended, middle three fingers folded (hang loose sign).',
    'Z': 'Index finger tracing a Z shape in the air.',
    'del': 'Control command: Delete previous character.',
    'nothing': 'Background state: No hand gesture or sign detected.',
    'space': 'Control command: Insert space character.'
}

def get_class_name(idx: int) -> str:
    """Returns the class name for a given model index."""
    if 0 <= idx < len(ASL_CLASSES):
        return ASL_CLASSES[idx]
    return f"Unknown ({idx})"

def get_class_description(label: str) -> str:
    """Returns the descriptive text for a given label string."""
    return CLASS_DESCRIPTIONS.get(label, "No detailed description available.")

def is_control_character(label: str) -> bool:
    """Returns True if the label is a control command (del, space, nothing)."""
    return label in ['del', 'nothing', 'space']
