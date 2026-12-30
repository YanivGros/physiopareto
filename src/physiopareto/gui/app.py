"""The Streamlit app. Start it with `physiopareto-gui` (`gui/__main__.py`), which binds it to localhost."""

import streamlit as st

from physiopareto.gui import state
from physiopareto.gui.views import (
    advanced,
    data,
    enrichment,
    export_page,
    fit,
    groups,
    preparation,
    significance,
    space_k,
    visualise,
)

# no page_title: each browser tab is then named after its page
st.set_page_config(page_icon=":material/change_history:", layout="wide")
state.init()

PAGES = [
    st.Page(data.render, title="Data", icon=":material/table:", url_path="data", default=True),
    st.Page(preparation.render, title="Preparation", icon=":material/filter_alt:", url_path="preparation"),
    st.Page(visualise.render, title="Visualise", icon=":material/scatter_plot:", url_path="visualise"),
    st.Page(space_k.render, title="Space and k", icon=":material/stacked_line_chart:", url_path="space-k"),
    st.Page(fit.render, title="Fit", icon=":material/change_history:", url_path="fit"),
    st.Page(significance.render, title="Significance", icon=":material/casino:", url_path="significance"),
    st.Page(enrichment.render, title="Enrichment", icon=":material/grid_on:", url_path="enrichment"),
    st.Page(groups.render, title="Groups", icon=":material/groups:", url_path="groups"),
    st.Page(advanced.render, title="Advanced", icon=":material/tune:", url_path="advanced"),
    st.Page(export_page.render, title="Export", icon=":material/download:", url_path="export"),
]
page = st.navigation(PAGES)
if page.title != "Data":      # the Data page proposes the columns itself, next to its table errors
    state.first_roles()
page.run()
state.sidebar()      # after the page, so it shows the settings the page just changed
