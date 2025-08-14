

import streamlit as st
import os
from langchain_cohere import ChatCohere
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.schema import AIMessage
import time

# Page configuration
st.set_page_config(
    page_title="Restaurant Name Generator",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #FF6B35;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .restaurant-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .name-item {
        background: rgba(255, 255, 255, 0.1);
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        border-left: 4px solid #FF6B35;
    }
    .api-setup-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 2rem 0;
        text-align: center;
    }
    .api-input-container {
        background: rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
    }
    .config-section {
        background: rgba(102, 126, 234, 0.1);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    .step-number {
        background: #FF6B35;
        color: white;
        border-radius: 50%;
        width: 30px;
        height: 30px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        margin-right: 10px;
    }
    .api-status-good {
        color: #28a745;
        font-weight: bold;
    }
    .api-status-missing {
        color: #dc3545;
        font-weight: bold;
    }
    .success-banner {
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'generated_names' not in st.session_state:
    st.session_state.generated_names = {}
if 'api_keys_validated' not in st.session_state:
    st.session_state.api_keys_validated = False
if 'show_generator' not in st.session_state:
    st.session_state.show_generator = False

def validate_api_keys(cohere_key, gemini_key):
    """Validate API keys by attempting to initialize LLMs"""
    try:
        if not cohere_key.strip() or not gemini_key.strip():
            return False, "Both API keys are required"
        
        # Test Cohere
        cohere_llm = ChatCohere(
            cohere_api_key=cohere_key,
            model="command-r-plus",
            temperature=0.8
        )
        
        # Test Gemini
        gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=gemini_key,
            temperature=0.7
        )
        
        return True, "API keys validated successfully!"
    except Exception as e:
        return False, f"API validation error: {str(e)}"

def initialize_llms(cohere_key, gemini_key):
    """Initialize the language models"""
    try:
        cohere_llm = ChatCohere(
            cohere_api_key=cohere_key,
            model="command-r-plus",
            temperature=0.8
        )
        
        gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=gemini_key,
            temperature=0.7
        )
        
        return cohere_llm, gemini_llm, True
    except Exception as e:
        st.error(f"Error initializing LLMs: {str(e)}")
        return None, None, False

def create_prompt_template():
    """Create the prompt template for restaurant name generation"""
    template = """
    You are a creative restaurant naming expert. Generate {num_names} unique and catchy restaurant names for a {cuisine_type} restaurant.
    
    Additional context:
    - Style preference: {style}
    - Target atmosphere: {atmosphere}
    - Location type: {location}
    
    Requirements:
    - Names should be memorable and easy to pronounce
    - Consider the cuisine type and cultural context
    - Match the specified style and atmosphere
    - Avoid generic or overused names
    - Each name should be creative and distinctive
    
    Format your response as a numbered list with just the restaurant names, one per line.
    """
    
    return PromptTemplate(
        input_variables=["num_names", "cuisine_type", "style", "atmosphere", "location"],
        template=template
    )

def generate_names_with_llm(llm, chain, params, llm_name):
    """Generate restaurant names using specified LLM"""
    try:
        with st.spinner(f"Generating names with {llm_name}..."):
            response = chain.run(**params)
            
            # Parse the response to extract names
            names = []
            for line in response.split('\n'):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                    # Remove numbering and clean up
                    name = line.split('.', 1)[-1].strip() if '.' in line else line
                    name = name.lstrip('- •').strip()
                    if name:
                        names.append(name)
            
            return names if names else [response.strip()]
    except Exception as e:
        st.error(f"Error with {llm_name}: {str(e)}")
        return []

def display_generated_names(names, title, color="#667eea"):
    """Display generated names in a styled card"""
    if names:
        st.markdown(f"""
        <div class="restaurant-card" style="background: linear-gradient(135deg, {color} 0%, #764ba2 100%);">
            <h3 style="margin-top: 0;">{title}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        for i, name in enumerate(names, 1):
            st.markdown(f"""
            <div class="name-item">
                <strong>{i}. {name}</strong>
            </div>
            """, unsafe_allow_html=True)

# Main app layout
st.markdown('<h1 class="main-header">🍽️ Restaurant Name Generator</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Generate creative restaurant names using AI-powered language models</p>', unsafe_allow_html=True)

# Step 1: API Keys Setup
if not st.session_state.show_generator:
    st.markdown("""
    <div class="api-setup-card">
        <h2>🚀 Let's Get Started!</h2>
        <p>To generate amazing restaurant names, we need to connect to AI services. Don't worry - it's quick and easy!</p>
    </div>
    """, unsafe_allow_html=True)
    
    # API Keys Input Section
    st.markdown('<div class="step-number">1</div><strong>Enter Your API Keys</strong>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="api-input-container">
            <h4>🤖 Cohere API Key</h4>
            <p>Get your free API key from <a href="https://dashboard.cohere.ai/" target="_blank" style="color: #FFD700;">Cohere Dashboard</a></p>
        </div>
        """, unsafe_allow_html=True)
        
        cohere_key = st.text_input(
            "Enter Cohere API Key",
            type="password",
            key="cohere_input",
            placeholder="co-xxxxxxxxxxxxxxxxx",
            help="Visit https://dashboard.cohere.ai/ to get your free API key"
        )
    
    with col2:
        st.markdown("""
        <div class="api-input-container">
            <h4>🔮 Gemini API Key</h4>
            <p>Get your free API key from <a href="https://makersuite.google.com/" target="_blank" style="color: #FFD700;">Google AI Studio</a></p>
        </div>
        """, unsafe_allow_html=True)
        
        gemini_key = st.text_input(
            "Enter Gemini API Key",
            type="password",
            key="gemini_input",
            placeholder="AIxxxxxxxxxxxxxxxxx",
            help="Visit https://makersuite.google.com/ to get your free API key"
        )
    
    # API Status Display
    st.markdown("### 📊 API Status")
    col1, col2 = st.columns(2)
    
    with col1:
        if cohere_key:
            st.markdown('<p class="api-status-good">✅ Cohere API Key Provided</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="api-status-missing">❌ Cohere API Key Required</p>', unsafe_allow_html=True)
    
    with col2:
        if gemini_key:
            st.markdown('<p class="api-status-good">✅ Gemini API Key Provided</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="api-status-missing">❌ Gemini API Key Required</p>', unsafe_allow_html=True)
    
    # Validate and Proceed Button
    if st.button("🔑 Validate API Keys & Continue", type="primary", use_container_width=True):
        if cohere_key and gemini_key:
            with st.spinner("Validating API keys..."):
                is_valid, message = validate_api_keys(cohere_key, gemini_key)
                
                if is_valid:
                    st.session_state.cohere_api_key = cohere_key
                    st.session_state.gemini_api_key = gemini_key
                    st.session_state.api_keys_validated = True
                    st.session_state.show_generator = True
                    st.markdown('<div class="success-banner">🎉 API Keys Validated Successfully! Redirecting to name generator...</div>', unsafe_allow_html=True)
                    time.sleep(2)
                    st.rerun()
                else:
                    st.error(f"❌ {message}")
        else:
            st.error("⚠️ Please provide both API keys to continue.")
    
    # Help Section
    st.markdown("---")
    st.markdown("### ❓ Need Help Getting API Keys?")
    
    with st.expander("📚 Step-by-Step Guide"):
        st.markdown("""
        **For Cohere API:**
        1. Visit [dashboard.cohere.ai](https://dashboard.cohere.ai/)
        2. Sign up or log in to your account
        3. Navigate to API Keys section
        4. Create a new API key
        5. Copy and paste it above
        
        **For Gemini API:**
        1. Visit [makersuite.google.com](https://makersuite.google.com/)
        2. Sign in with your Google account
        3. Click "Get API Key" 
        4. Create a new API key
        5. Copy and paste it above
        
        **Both services offer free tiers perfect for testing!**
        """)

# Step 2: Restaurant Name Generator
else:
    # Show current API status
    st.markdown("""
    <div class="success-banner">
        🔑 API Keys Active | Ready to Generate Names
    </div>
    """, unsafe_allow_html=True)
    
    # Option to reset API keys
    if st.button("🔄 Change API Keys", key="reset_keys"):
        st.session_state.show_generator = False
        st.session_state.api_keys_validated = False
        st.rerun()
    
    # Restaurant Configuration
    st.markdown("""
    <div class="config-section">
        <h2>🎯 Configure Your Restaurant</h2>
        <p>Tell us about your restaurant concept to generate the perfect names!</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        cuisine_type = st.selectbox(
            "🍝 Cuisine Type",
            ["Italian", "Chinese", "Mexican", "Indian", "Japanese", "French", "American", "Thai", "Mediterranean", "Fusion", "Vegetarian", "Seafood", "Steakhouse", "Pizza", "Burger", "Cafe", "Bakery", "Other"],
            help="Select the main cuisine type for your restaurant"
        )
        
        if cuisine_type == "Other":
            cuisine_type = st.text_input("Specify cuisine type:", placeholder="e.g., Korean, Ethiopian")
        
        style = st.selectbox(
            "🎨 Naming Style",
            ["Modern & Trendy", "Classic & Traditional", "Playful & Fun", "Elegant & Sophisticated", "Rustic & Homey", "Minimalist", "Cultural/Authentic"],
            help="Choose the style that best fits your restaurant concept"
        )
    
    with col2:
        atmosphere = st.selectbox(
            "🌟 Target Atmosphere",
            ["Casual Dining", "Fine Dining", "Fast Casual", "Family-Friendly", "Romantic", "Trendy/Hip", "Cozy/Intimate", "Lively/Energetic"],
            help="Select the atmosphere you want to create"
        )
        
        location = st.selectbox(
            "📍 Location Type",
            ["Urban/City Center", "Suburban", "Beachside", "Mountain/Countryside", "Shopping Mall", "Downtown", "Neighborhood", "Tourist Area"],
            help="Where will your restaurant be located?"
        )
        
        num_names = st.slider(
            "🔢 Number of Names per AI Model",
            min_value=3,
            max_value=10,
            value=5,
            help="How many names should each AI model generate?"
        )
    
    # Generate Names Button
    if st.button("🎲 Generate Restaurant Names", type="primary", use_container_width=True):
        # Initialize LLMs
        cohere_llm, gemini_llm, success = initialize_llms(
            st.session_state.cohere_api_key, 
            st.session_state.gemini_api_key
        )
        
        if success:
            # Create prompt template and chains
            prompt_template = create_prompt_template()
            cohere_chain = LLMChain(llm=cohere_llm, prompt=prompt_template)
            gemini_chain = LLMChain(llm=gemini_llm, prompt=prompt_template)
            
            # Parameters for generation
            params = {
                "num_names": num_names,
                "cuisine_type": cuisine_type,
                "style": style,
                "atmosphere": atmosphere,
                "location": location
            }
            
            st.markdown("### 🎨 Generated Restaurant Names")
            
            # Create two columns for side-by-side display
            col1, col2 = st.columns(2)
            
            # Generate with both models
            with col1:
                st.markdown("#### 🤖 Cohere AI Suggestions")
                cohere_names = generate_names_with_llm(cohere_llm, cohere_chain, params, "Cohere")
                if cohere_names:
                    display_generated_names(cohere_names, "Creative Names by Cohere", "#FF6B35")
                    st.session_state.generated_names['cohere'] = cohere_names
            
            with col2:
                st.markdown("#### 🔮 Gemini AI Suggestions")
                gemini_names = generate_names_with_llm(gemini_llm, gemini_chain, params, "Gemini")
                if gemini_names:
                    display_generated_names(gemini_names, "Creative Names by Gemini", "#4285F4")
                    st.session_state.generated_names['gemini'] = gemini_names
            
            # Success message and export
            if cohere_names or gemini_names:
                st.markdown(f"""
                <div class="success-banner">
                    ✨ Successfully generated {len(cohere_names + gemini_names)} unique restaurant names!
                </div>
                """, unsafe_allow_html=True)
                
                # Export functionality
                st.markdown("### 📁 Export Your Names")
                
                all_names = []
                if cohere_names:
                    all_names.extend([f"Cohere: {name}" for name in cohere_names])
                if gemini_names:
                    all_names.extend([f"Gemini: {name}" for name in gemini_names])
                
                if all_names:
                    export_text = f"""Restaurant Name Generator Results
===========================================
Cuisine Type: {cuisine_type}
Style: {style}
Atmosphere: {atmosphere}
Location: {location}
Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}

Generated Names:
{'='*20}
""" + '\n'.join([f"{i+1}. {name}" for i, name in enumerate(all_names)])
                    
                    st.download_button(
                        label="📥 Download Names as Text File",
                        data=export_text,
                        file_name=f"restaurant_names_{cuisine_type.lower().replace(' ', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                    
                    # Generate more names button
                    if st.button("🔄 Generate More Names", use_container_width=True):
                        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🍽️ Restaurant Name Generator | Powered by LangChain, Cohere & Gemini</p>
    <p>Generate creative and memorable restaurant names with AI assistance</p>
    <p><em>Built with Streamlit ❤️</em></p>
</div>
""", unsafe_allow_html=True)