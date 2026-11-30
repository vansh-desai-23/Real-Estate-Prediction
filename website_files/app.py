"""Simple historical property estimator. Run with Streamlit."""
import json
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk
import backend as b

st.set_page_config(page_title='Property estimate',page_icon='🏠',layout='wide')

st.html("""<style>
.stApp {background:#f7f5f0;color:#172c3d;}
.block-container {max-width:1180px;padding-top:2.5rem;padding-bottom:4rem;}
h1 {font-size:2.7rem!important;letter-spacing:-.07rem;font-weight:700!important;}
h2,h3 {letter-spacing:-.025rem;}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:18px!important;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:18px;}
[data-testid="stButton"] button {border-radius:10px;min-height:42px;font-weight:600;}
[data-testid="stMetricValue"] {font-size:2.8rem;letter-spacing:-.08rem;color:#0b756b;}
[data-testid="stCaptionContainer"] {color:#637383;}
[data-testid="stExpander"] {background:white;border-radius:12px;}
[data-testid="stSelectbox"] [data-baseweb="select"]>div {border-radius:9px;}
[data-testid="stTextInput"] input {border-radius:9px;}
@media(max-width:700px) {.block-container {padding:1.2rem;} h1 {font-size:2rem!important;}}
</style>""")

@st.cache_data
def counties():return b.query("SELECT DISTINCT county FROM features WHERE year(sale_date)>=2022 ORDER BY county")['county'].tolist()
@st.cache_data(max_entries=64)
def find_properties(county,kind,prefix,area_range,room_range):
    return b.search(county,None,kind,prefix,area_range,room_range)
@st.cache_data(max_entries=64)
def get_record(key):return b.record(key)
@st.cache_data(max_entries=128)
def get_nearby_1000(key,model,encoding_version=2):return b.nearest_flats(get_record(key),model)

def model_label(label):
    name=label.replace(" (selected)"," (raw target)")
    return name+" (Recommended)" if label in list(b.MODELS)[:3] else name


def property_label(r,index):
    area=f'{r.epc_total_floor_area:g} m²' if pd.notna(r.epc_total_floor_area) else 'Area unavailable'
    return f"{r.postcode} · {area} · {pd.Timestamp(r.sale_date):%d %b %Y} · Property {index}"


def main():
    st.caption('PROPERTY ATLAS  /  ENGLAND & WALES')
    st.title('Find a place. Explore its value.')
    st.write('Discover properties and compare estimates in one place.')
    st.caption('Historical property explorer · 2022–2023')
    st.caption('Search includes records with measured floor area of 10–1,000 m² and 1–30 habitable rooms.')
    with st.container(border=True):
        st.subheader('01  Find your property')
        left,right,postcode_col=st.columns([2,1.4,1.4])
        choices=counties();default=choices.index('WEST MIDLANDS') if 'WEST MIDLANDS' in choices else 0
        county=left.selectbox('Location',choices,index=default,format_func=str.title)
        kind=right.selectbox('Property type',list(b.TYPE_NAMES),format_func=b.TYPE_NAMES.get,index=3)
        prefix=postcode_col.text_input('Postcode (optional)',placeholder='e.g. B11')

        left,right=st.columns(2)
        area_range=left.slider('Floor area range (m²)',10,1000,(10,1000),step=5)
        room_range=right.slider('Number of rooms',1,30,(1,30),help='Habitable rooms, not bedrooms alone.')
        try:options=find_properties(county,kind,prefix,area_range,room_range)
        except ValueError:st.info('Enter a postcode using letters and numbers.');return
        if options.empty:st.info('No matching properties. Try a broader postcode or another location.');return
    st.subheader(f'{len(options):,} properties to explore')
    filter_key=hashlib.sha256(str((county,kind,prefix,area_range,room_range)).encode()).hexdigest()[:10]
    pages=(len(options)+5)//6
    page=st.selectbox('Results page',range(1,pages+1),format_func=lambda p:f'Page {p} of {pages}',key='page_'+filter_key)
    visible=options.iloc[(page-1)*6:page*6]
    selection_key='property_'+filter_key
    if st.session_state.get(selection_key) not in set(visible.transactionid):
        st.session_state[selection_key]=visible.iloc[0].transactionid
    def choose_property(transactionid):st.session_state[selection_key]=transactionid
    for start in range(0,len(visible),3):
        cards=st.columns(3)
        for col,r in zip(cards,visible.iloc[start:start+3].itertuples()):
            with col.container(border=True):
                st.caption(b.TYPE_NAMES.get(r.propertytype,'Property').upper())
                st.subheader(r.postcode)
                st.write(f'**{r.epc_total_floor_area:g} m²**  ·  **{r.epc_number_habitable_rooms:g} rooms**')
                st.caption(f'{pd.Timestamp(r.sale_date):%d %B %Y}')
                selected=st.session_state[selection_key]==r.transactionid
                st.button('Selected ✓' if selected else 'Choose property',key='choose_'+r.transactionid,type='primary' if selected else 'secondary',width='stretch',on_click=choose_property,args=(r.transactionid,))
    key=st.session_state[selection_key]
    with st.container(border=True):
        st.subheader('02  Your estimate')
        row=get_record(key)
        year=pd.Timestamp(row['sale_date']).year
        area=f"{row['epc_total_floor_area']:g} m²" if pd.notna(row['epc_total_floor_area']) else 'Area unavailable'
        rooms=f"{row['epc_number_habitable_rooms']:g} rooms" if pd.notna(row['epc_number_habitable_rooms']) else 'Rooms unavailable'
        st.caption(f"{b.TYPE_NAMES.get(row['propertytype'])} · {area} · {rooms}")
        model=st.selectbox('Prediction model',list(b.MODELS),format_func=model_label)
        signature=(key,model,2)
        if st.session_state.get('active_selection') != signature:
            st.session_state.pop('estimate',None)
            st.session_state['active_selection']=signature
        if st.button('Show estimate',type='primary',width='stretch'):
            with st.spinner('Estimating…'):
                prices,_=b.predictions(row,[model])
            st.session_state['estimate']={'signature':signature,'price':prices[model]}
    result=st.session_state.get('estimate')
    if result is None or result['signature']!=signature:return
    prediction=result['price'];calibration=json.loads((b.PHASE6/'uncertainty.json').read_text());q=calibration['radius_gbp']
    details,map_column=st.columns([1,1.8],gap='large')
    with details:
        with st.container(border=True):
            st.caption(row['postcode']+' · '+b.TYPE_NAMES.get(row['propertytype'],'Property'))
            st.metric('Estimated price',f'£{prediction:,.0f}')
            st.caption(model_label(model))
            st.caption(f"At {pd.Timestamp(row['sale_date']):%d %B %Y}")
            if model=='XGBoost (selected)':
                st.caption('Estimated range')
                st.write(f'£{max(0,prediction-q):,.0f} – £{prediction+q:,.0f}')
                st.caption(f"Fixed margin ±£{q:,.0f}, calibrated on 2022 temporal sales; the lower bound is clipped at £0.")
                with st.expander('How reliable is this range?'):
                    st.write(f"Observed 2023 coverage: {calibration['test']['coverage']:.2%} on the temporal holdout and {calibration['geographic']['coverage']:.2%} in unseen districts.")
                    st.write(f"For expensive properties (above the training-price 90th percentile), coverage is lower: {calibration['test']['price_bands']['2']['coverage']:.2%} and {calibration['geographic']['price_bands']['2']['coverage']:.2%}, respectively. This is a calibrated model-error range, not a property-specific confidence guarantee.")
        with st.expander('Compare estimates'):
            prices,_=b.predictions(row,list(b.MODELS)[:3])
            for label,value in prices.items():
                left,right=st.columns([2,1]);left.write(label.replace(' (selected)',' · main estimate'));right.write(f'**£{value:,.0f}**')
    with map_column:
        st.subheader('Nearby model estimates')
        st.caption('Up to 1,000 distinct held-out flats at their recorded sale dates in 2022–2023. Pins use representative postcode locations.')
        postcode_filter=''.join(prefix.upper().split())
        st.caption('Postcode locations · Teal: your selection · '+('Soft red: matching postcode · ' if postcode_filter else '')+'Blue: other flats')
        with st.spinner('Estimating nearby flats…'):comps=get_nearby_1000(key,model)
        if comps is None:st.info('No coordinates available for this property.')
        elif comps.empty:st.info('No nearby flats found.')
        else:
            points=comps.copy()
            matched=points['postcode'].fillna('').str.upper().str.replace(' ','',regex=False).str.startswith(postcode_filter) if postcode_filter else pd.Series(False,index=points.index)
            points['label']=np.where(matched,'Flat in your postcode search','Nearby flat')
            points['colour']=[[232,139,139,210] if match else [59,130,246,170] for match in matched]
            points['radius']=np.where(matched,90,35)
            points['postcode_match']=matched
            points=points.sort_values('postcode_match',kind='stable')
            points['price_label']=points['estimated_price'].map(lambda v:f'Estimated £{v:,.0f}')
            points['date_label']=points['sale_date'].astype(str)
            subject=pd.DataFrame([{'latitude':row['latitude'],'longitude':row['longitude'],'postcode':row['postcode'],'label':'Your selection','colour':[13,148,136,255],'radius':35,'price_label':f'Estimated £{prediction:,.0f}','date_label':str(row['sale_date'])[:10]}])
            points=pd.concat([points,subject],ignore_index=True)
            layer=pdk.Layer('ScatterplotLayer',points,get_position='[longitude, latitude]',get_fill_color='colour',get_radius='radius',radius_min_pixels=6,pickable=True)
            st.pydeck_chart(pdk.Deck(layers=[layer],initial_view_state=pdk.ViewState(latitude=row['latitude'],longitude=row['longitude'],zoom=12),map_style='light',tooltip={'text':'{label}\n{postcode}\n{price_label}\n{date_label}'}))
            st.caption(f'{len(comps)} nearby model estimates ·  {model_label(model)}')
            with st.expander('View all nearby estimates'):
                st.dataframe(comps[['postcode','estimated_price','epc_total_floor_area','epc_number_habitable_rooms','distance_km']].rename(columns={'postcode':'Postcode','estimated_price':'Estimated price (£)','epc_total_floor_area':'Area (m²)','epc_number_habitable_rooms':'Rooms','distance_km':'Distance (km)'}),hide_index=True)

try:main()
except (FileNotFoundError,ValueError):
    st.error('This estimate is unavailable right now. Please try another property or restart the app.')
