import streamlit as st
import pandas as pd
import os
import sys
import subprocess


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Traffic Flow Optimization",
    page_icon="🚦",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f5f7fa;
    }

    .title {
        font-size: 42px;
        font-weight: 700;
        color: #1f2937;
    }

    .subtitle {
        font-size: 18px;
        color: #64748b;
        margin-bottom: 20px;
    }

    .section-title {
        font-size: 28px;
        font-weight: 700;
        color: #1f2937;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FILE PATHS
# ============================================================

DENSITY_CSV = "results/reports/traffic_density.csv"

OPTIMIZATION_CSV = "results/reports/signal_optimization.csv"

SIMULATION_CSV = "results/reports/simulation_results.csv"

DETECTION_VIDEO = "results/videos/vehicle_detection.mp4"

TRACKING_VIDEO = "results/videos/vehicle_tracking.mp4"

DENSITY_VIDEO = "results/videos/traffic_density.mp4"

UPLOADED_VIDEO = "dataset/videos/uploaded_traffic.mp4"


# ============================================================
# PROJECT TITLE
# ============================================================

st.markdown(
    """
    <div class="title">
        🚦 AI-Powered Traffic Flow Optimization System
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Computer Vision • YOLO Vehicle Detection •
        Traffic Density • Adaptive Signal Optimization
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 🎥 TEST NEW TRAFFIC VIDEO
# ============================================================

st.header("🎥 Test New Traffic Video")

st.write(
    """
    Upload a traffic video to test the complete
    AI-powered traffic-flow optimization system.
    """
)


uploaded_video = st.file_uploader(
    "📂 Upload Traffic Video",
    type=[
        "mp4",
        "avi",
        "mov",
        "mkv"
    ],
    help="Upload a road, highway, or traffic-intersection video."
)


# ============================================================
# HANDLE UPLOADED VIDEO
# ============================================================

if uploaded_video is not None:

    input_directory = "dataset/videos"

    os.makedirs(
        input_directory,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save uploaded video
    # --------------------------------------------------------

    try:

        with open(
            UPLOADED_VIDEO,
            "wb"
        ) as file:

            file.write(
                uploaded_video.getbuffer()
            )

        st.success(
            f"✅ Video uploaded successfully: "
            f"{uploaded_video.name}"
        )

    except Exception as e:

        st.error(
            f"❌ Could not save uploaded video: {e}"
        )


    # --------------------------------------------------------
    # Video information
    # --------------------------------------------------------

    if os.path.exists(UPLOADED_VIDEO):

        file_size_mb = (
            os.path.getsize(UPLOADED_VIDEO)
            / (1024 * 1024)
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "🎥 Video Name",
                uploaded_video.name
            )

        with col2:

            st.metric(
                "📦 File Size",
                f"{file_size_mb:.2f} MB"
            )


        # ----------------------------------------------------
        # Video preview
        # ----------------------------------------------------

        st.subheader(
            "▶️ Uploaded Video Preview"
        )

        st.video(
            UPLOADED_VIDEO
        )


        # ----------------------------------------------------
        # AI pipeline
        # ----------------------------------------------------

        st.info(
            """
            🚦 **AI Processing Pipeline**

            1. 🔍 YOLO Vehicle Detection
            2. 🚗 Vehicle Tracking
            3. 📊 Traffic Density Calculation
            4. 🚦 Congestion Classification
            5. 🧠 Adaptive Signal Optimization
            6. 🧪 Traffic Signal Simulation
            7. 📈 Performance Evaluation
            """
        )


        # ----------------------------------------------------
        # Run analysis
        # ----------------------------------------------------

        st.subheader(
            "🚀 Run AI Traffic Analysis"
        )

        run_analysis = st.button(
            "🚀 Run Full AI Analysis",
            width="stretch",
            type="primary"
        )


        # ====================================================
        # RUN COMPLETE PIPELINE
        # ====================================================

        if run_analysis:

            st.write(
                "### ⚙️ Processing Traffic Video"
            )

            pipeline_steps = [

                (
                    "🔍 YOLO Vehicle Detection",
                    "src/vehicle_detection.py"
                ),

                (
                    "🚗 Vehicle Tracking",
                    "src/vehicle_tracking.py"
                ),

                (
                    "📊 Traffic Density Analysis",
                    "src/traffic_density.py"
                ),

                (
                    "🚦 Adaptive Signal Optimization",
                    "src/signal_optimization.py"
                ),

                (
                    "🧪 Traffic Signal Simulation",
                    "src/signal_simulation.py"
                )

            ]


            progress_bar = st.progress(0)

            status_placeholder = st.empty()

            pipeline_success = True


            # ------------------------------------------------
            # Execute each Python module
            # ------------------------------------------------

            for index, (
                step_name,
                script_path
            ) in enumerate(pipeline_steps):

                status_placeholder.info(
                    f"⏳ Running: {step_name}"
                )


                # Check script exists

                if not os.path.exists(script_path):

                    pipeline_success = False

                    st.error(
                        f"❌ Script not found: {script_path}"
                    )

                    break


                try:

                    result = subprocess.run(
                        [
                            sys.executable,
                            script_path
                        ],
                        capture_output=True,
                        text=True
                    )


                    # ----------------------------------------
                    # Failed
                    # ----------------------------------------

                    if result.returncode != 0:

                        pipeline_success = False

                        st.error(
                            f"❌ {step_name} failed."
                        )


                        if result.stdout:

                            st.code(
                                result.stdout,
                                language="text"
                            )


                        if result.stderr:

                            st.code(
                                result.stderr,
                                language="text"
                            )

                        break


                    # ----------------------------------------
                    # Successful
                    # ----------------------------------------

                    else:

                        st.success(
                            f"✅ {step_name} completed"
                        )


                        # Show script output in expandable area

                        if result.stdout:

                            with st.expander(
                                f"📋 {step_name} output"
                            ):

                                st.code(
                                    result.stdout,
                                    language="text"
                                )


                except Exception as e:

                    pipeline_success = False

                    st.error(
                        f"❌ Error while running "
                        f"{step_name}: {e}"
                    )

                    break


                progress_bar.progress(
                    (index + 1)
                    / len(pipeline_steps)
                )


            # =================================================
            # PIPELINE COMPLETED
            # =================================================

            if pipeline_success:

                progress_bar.progress(1.0)

                status_placeholder.success(
                    "🎉 Complete AI traffic analysis finished!"
                )

                st.success(
                    """
                    🚦 **All AI traffic-processing modules
                    completed successfully.**

                    The dashboard will now load the
                    newly generated results.
                    """
                )

                st.rerun()


else:

    st.info(
        "📂 Upload a traffic video above to start testing."
    )


st.divider()


# ============================================================
# LOAD TRAFFIC DENSITY DATA
# ============================================================

density_data = None


if os.path.exists(DENSITY_CSV):

    try:

        density_data = pd.read_csv(
            DENSITY_CSV
        )

    except Exception as e:

        st.error(
            f"❌ Could not read traffic density data: {e}"
        )


# ============================================================
# TRAFFIC METRICS
# ============================================================

average_vehicles = 0
maximum_vehicles = 0
average_density = 0
maximum_density = 0


if (
    density_data is not None
    and not density_data.empty
):

    if "Vehicle_Count" in density_data.columns:

        average_vehicles = (
            density_data["Vehicle_Count"].mean()
        )

        maximum_vehicles = (
            density_data["Vehicle_Count"].max()
        )


    if "Density_Percent" in density_data.columns:

        average_density = (
            density_data["Density_Percent"].mean()
        )

        maximum_density = (
            density_data["Density_Percent"].max()
        )


# ============================================================
# 📊 TRAFFIC OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📊 Traffic Overview'
    '</div>',
    unsafe_allow_html=True
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "🚗 Average Vehicles",
        f"{average_vehicles:.2f}"
    )


with col2:

    st.metric(
        "🚘 Maximum Vehicles",
        f"{int(maximum_vehicles)}"
    )


with col3:

    st.metric(
        "📊 Average Density",
        f"{average_density:.2f}%"
    )


with col4:

    st.metric(
        "📈 Maximum Density",
        f"{maximum_density:.2f}%"
    )


st.divider()


# ============================================================
# 📈 TRAFFIC ANALYSIS
# ============================================================

st.header(
    "📈 Traffic Analysis"
)


if (
    density_data is not None
    and not density_data.empty
):

    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # Vehicle count graph
    # --------------------------------------------------------

    with col1:

        st.subheader(
            "🚗 Vehicle Count Over Time"
        )


        if (
            "Time_Seconds" in density_data.columns
            and
            "Vehicle_Count" in density_data.columns
        ):

            vehicle_chart = density_data[
                [
                    "Time_Seconds",
                    "Vehicle_Count"
                ]
            ].copy()


            vehicle_chart = (
                vehicle_chart
                .set_index("Time_Seconds")
            )


            st.line_chart(
                vehicle_chart
            )

        else:

            st.warning(
                "Vehicle count data unavailable."
            )


    # --------------------------------------------------------
    # Density graph
    # --------------------------------------------------------

    with col2:

        st.subheader(
            "📊 Traffic Density Over Time"
        )


        if (
            "Time_Seconds" in density_data.columns
            and
            "Density_Percent" in density_data.columns
        ):

            density_chart = density_data[
                [
                    "Time_Seconds",
                    "Density_Percent"
                ]
            ].copy()


            density_chart = (
                density_chart
                .set_index("Time_Seconds")
            )


            st.line_chart(
                density_chart
            )

        else:

            st.warning(
                "Traffic density data unavailable."
            )

else:

    st.warning(
        "⚠️ Traffic density data not found."
    )


st.divider()


# ============================================================
# 🚦 CURRENT TRAFFIC STATUS
# ============================================================

st.header(
    "🚦 Current Traffic Status"
)


if (
    density_data is not None
    and not density_data.empty
):

    latest = density_data.iloc[-1]


    current_density = float(
        latest.get(
            "Density_Percent",
            0
        )
    )


    current_vehicle_count = int(
        latest.get(
            "Vehicle_Count",
            0
        )
    )


    # --------------------------------------------------------
    # Congestion classification
    # --------------------------------------------------------

    if current_density < 33:

        congestion = "LOW"

        status_message = (
            "Traffic is flowing normally."
        )


    elif current_density < 66:

        congestion = "MEDIUM"

        status_message = (
            "Moderate traffic detected."
        )


    else:

        congestion = "HIGH"

        status_message = (
            "Heavy traffic detected."
        )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "🚗 Vehicles",
            current_vehicle_count
        )


    with col2:

        st.metric(
            "📊 Density",
            f"{current_density:.2f}%"
        )


    with col3:

        st.metric(
            "🚦 Congestion",
            congestion
        )


    if congestion == "LOW":

        st.success(
            f"🟢 {status_message}"
        )


    elif congestion == "MEDIUM":

        st.warning(
            f"🟡 {status_message}"
        )


    else:

        st.error(
            f"🔴 {status_message}"
        )


else:

    st.info(
        "Upload and process a traffic video to see current status."
    )


st.divider()


# ============================================================
# 🚦 ADAPTIVE TRAFFIC SIGNAL OPTIMIZATION
# ============================================================

st.header(
    "🚦 Adaptive Traffic Signal Optimization"
)


opt_df = None


if os.path.exists(OPTIMIZATION_CSV):

    try:

        opt_df = pd.read_csv(
            OPTIMIZATION_CSV
        )


        if not opt_df.empty:

            st.success(
                "✅ AI signal optimization results loaded"
            )


            # ------------------------------------------------
            # Metrics
            # ------------------------------------------------

            if "Average_Density" in opt_df.columns:

                avg_density = (
                    opt_df["Average_Density"].mean()
                )

            else:

                avg_density = 0


            if "Recommended_Green_Time" in opt_df.columns:

                avg_green = (
                    opt_df[
                        "Recommended_Green_Time"
                    ].mean()
                )

                min_green = (
                    opt_df[
                        "Recommended_Green_Time"
                    ].min()
                )

                max_green = (
                    opt_df[
                        "Recommended_Green_Time"
                    ].max()
                )

            else:

                avg_green = 0
                min_green = 0
                max_green = 0


            col1, col2, col3, col4 = st.columns(4)


            with col1:

                st.metric(
                    "Average Traffic Density",
                    f"{avg_density:.2f}%"
                )


            with col2:

                st.metric(
                    "Average Green Time",
                    f"{avg_green:.1f} sec"
                )


            with col3:

                st.metric(
                    "Minimum Green Time",
                    f"{min_green:.1f} sec"
                )


            with col4:

                st.metric(
                    "Maximum Green Time",
                    f"{max_green:.1f} sec"
                )


            # ------------------------------------------------
            # AI green time graph
            # ------------------------------------------------

            st.subheader(
                "🧠 AI Recommended Green Time"
            )


            if (
                "Time_Seconds" in opt_df.columns
                and
                "Recommended_Green_Time"
                in opt_df.columns
            ):

                chart_df = opt_df[
                    [
                        "Time_Seconds",
                        "Recommended_Green_Time"
                    ]
                ].copy()


                chart_df = (
                    chart_df
                    .set_index("Time_Seconds")
                )


                chart_df.columns = [
                    "AI Recommended Green Time"
                ]


                st.line_chart(
                    chart_df
                )


            # ------------------------------------------------
            # Congestion distribution
            # ------------------------------------------------

            st.subheader(
                "🚦 Congestion Distribution"
            )


            if "Congestion_Level" in opt_df.columns:

                congestion_counts = (
                    opt_df[
                        "Congestion_Level"
                    ]
                    .value_counts()
                    .reindex(
                        [
                            "LOW",
                            "MEDIUM",
                            "HIGH"
                        ],
                        fill_value=0
                    )
                )


                st.bar_chart(
                    congestion_counts
                )


            # ------------------------------------------------
            # Fixed vs adaptive
            # ------------------------------------------------

            st.subheader(
                "📊 Fixed Signal vs AI Adaptive Signal"
            )


            if (
                "Time_Seconds" in opt_df.columns
                and
                "Fixed_Green_Time" in opt_df.columns
                and
                "Recommended_Green_Time"
                in opt_df.columns
            ):

                comparison_df = opt_df[
                    [
                        "Time_Seconds",
                        "Fixed_Green_Time",
                        "Recommended_Green_Time"
                    ]
                ].copy()


                comparison_df = (
                    comparison_df
                    .set_index("Time_Seconds")
                )


                comparison_df.columns = [
                    "Fixed Signal",
                    "AI Adaptive Signal"
                ]


                st.line_chart(
                    comparison_df
                )


            # ------------------------------------------------
            # Green-time difference
            # ------------------------------------------------

            st.subheader(
                "📈 Green-Time Difference"
            )


            if "Green_Time_Difference" in opt_df.columns:

                difference_df = opt_df[
                    [
                        "Time_Seconds",
                        "Green_Time_Difference"
                    ]
                ].copy()


                difference_df = (
                    difference_df
                    .set_index("Time_Seconds")
                )


                st.line_chart(
                    difference_df
                )


            # ------------------------------------------------
            # Adaptive decisions
            # ------------------------------------------------

            st.subheader(
                "🧠 Adaptive Signal Decisions"
            )


            display_columns = [

                "Time_Seconds",
                "Average_Vehicles",
                "Maximum_Vehicles",
                "Average_Density",
                "Congestion_Level",
                "Recommended_Green_Time",
                "Fixed_Green_Time",
                "Green_Time_Difference"

            ]


            available_columns = [

                column

                for column in display_columns

                if column in opt_df.columns

            ]


            if available_columns:

                st.dataframe(
                    opt_df[
                        available_columns
                    ],
                    width="stretch",
                    hide_index=True
                )

            else:

                st.dataframe(
                    opt_df,
                    width="stretch",
                    hide_index=True
                )


        else:

            st.warning(
                "⚠️ Signal optimization CSV is empty."
            )


    except Exception as e:

        st.error(
            f"❌ Could not read signal optimization data: {e}"
        )


else:

    st.warning(
        "⚠️ Signal optimization data not found."
    )

    st.info(
        "Run the complete AI analysis pipeline."
    )


st.divider()


# ============================================================
# 🧪 TRAFFIC SIGNAL SIMULATION
# ============================================================

st.header(
    "🧪 Traffic Signal Simulation"
)


simulation_df = None


fixed_wait = 0
adaptive_wait = 0

fixed_vehicles = 0
adaptive_vehicles = 0

waiting_improvement = 0
service_improvement = 0


# ============================================================
# LOAD SIMULATION CSV
# ============================================================

if os.path.exists(SIMULATION_CSV):

    try:

        simulation_df = pd.read_csv(
            SIMULATION_CSV
        )


        if not simulation_df.empty:

            st.success(
                "✅ Simulation results loaded"
            )


            # ------------------------------------------------
            # Fixed waiting time
            # ------------------------------------------------

            if "Fixed_Estimated_Wait" in simulation_df.columns:

                fixed_wait = simulation_df[
                    "Fixed_Estimated_Wait"
                ].mean()


            # ------------------------------------------------
            # Adaptive waiting time
            # ------------------------------------------------

            if "Adaptive_Estimated_Wait" in simulation_df.columns:

                adaptive_wait = simulation_df[
                    "Adaptive_Estimated_Wait"
                ].mean()


            # ------------------------------------------------
            # Fixed vehicles served
            # ------------------------------------------------

            if "Fixed_Vehicles_Served" in simulation_df.columns:

                fixed_vehicles = simulation_df[
                    "Fixed_Vehicles_Served"
                ].sum()


            # ------------------------------------------------
            # Adaptive vehicles served
            # ------------------------------------------------

            if "Adaptive_Vehicles_Served" in simulation_df.columns:

                adaptive_vehicles = simulation_df[
                    "Adaptive_Vehicles_Served"
                ].sum()


            # ------------------------------------------------
            # Waiting improvement
            # ------------------------------------------------

            if fixed_wait > 0:

                waiting_improvement = (
                    (
                        fixed_wait
                        - adaptive_wait
                    )
                    / fixed_wait
                ) * 100

            else:

                waiting_improvement = 0


            # ------------------------------------------------
            # Service improvement
            # ------------------------------------------------

            if fixed_vehicles > 0:

                service_improvement = (
                    (
                        adaptive_vehicles
                        - fixed_vehicles
                    )
                    / fixed_vehicles
                ) * 100

            else:

                service_improvement = 0


            # =================================================
            # SIMULATION KPI
            # =================================================

            st.subheader(
                "📊 Fixed vs Adaptive Performance"
            )


            col1, col2, col3, col4 = st.columns(4)


            with col1:

                st.metric(
                    "⏱️ Fixed Signal Wait",
                    f"{fixed_wait:.2f}"
                )


            with col2:

                st.metric(
                    "🧠 Adaptive Signal Wait",
                    f"{adaptive_wait:.2f}"
                )


            with col3:

                st.metric(
                    "📉 Waiting Improvement",
                    f"{waiting_improvement:.2f}%"
                )


            with col4:

                st.metric(
                    "🚗 Service Improvement",
                    f"{service_improvement:.2f}%"
                )


            # ------------------------------------------------
            # Result message
            # ------------------------------------------------

            if waiting_improvement > 0:

                st.success(
                    f"""
                    🚦 **Adaptive signal control performed better
                    in this simulation.**

                    Estimated waiting time decreased by
                    **{waiting_improvement:.2f}%** compared
                    with the fixed-time signal.
                    """
                )


            elif waiting_improvement < 0:

                st.warning(
                    """
                    ⚠️ The current simulation does not show
                    an improvement over the fixed-time signal.
                    """
                )


            else:

                st.info(
                    """
                    ℹ️ Both strategies produced the same
                    estimated waiting time.
                    """
                )


            # =================================================
            # VEHICLES SERVED
            # =================================================

            st.subheader(
                "🚗 Vehicles Served"
            )


            col1, col2 = st.columns(2)


            with col1:

                st.metric(
                    "Fixed Signal",
                    f"{fixed_vehicles:.2f}"
                )


            with col2:

                st.metric(
                    "AI Adaptive Signal",
                    f"{adaptive_vehicles:.2f}"
                )


            # =================================================
            # WAITING TIME CHART
            # =================================================

            st.subheader(
                "⏱️ Waiting-Time Comparison"
            )


            wait_chart = pd.DataFrame({

                "Signal Strategy": [
                    "Fixed Signal",
                    "AI Adaptive Signal"
                ],

                "Waiting Time": [
                    fixed_wait,
                    adaptive_wait
                ]

            })


            st.bar_chart(
                wait_chart.set_index(
                    "Signal Strategy"
                )
            )


            # =================================================
            # RAW SIMULATION DATA
            # =================================================

            st.subheader(
                "📋 Simulation Results"
            )


            st.dataframe(
                simulation_df,
                width="stretch",
                hide_index=True
            )


        else:

            st.warning(
                "⚠️ Simulation results CSV is empty."
            )


    except Exception as e:

        st.error(
            f"❌ Could not read simulation data: {e}"
        )


else:

    st.warning(
        "⚠️ Simulation results not found."
    )

    st.info(
        "Upload a traffic video and run the complete AI analysis."
    )


st.divider()


# ============================================================
# 🏆 PROJECT PERFORMANCE
# ============================================================

st.header(
    "🏆 Project Performance"
)


if (
    simulation_df is not None
    and not simulation_df.empty
):

    # ========================================================
    # PERFORMANCE KPI
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "⏱️ Fixed Signal Wait",
            f"{fixed_wait:.2f}"
        )


    with col2:

        st.metric(
            "🧠 Adaptive Signal Wait",
            f"{adaptive_wait:.2f}"
        )


    with col3:

        st.metric(
            "📉 Waiting-Time Improvement",
            f"{waiting_improvement:.2f}%"
        )


    with col4:

        st.metric(
            "🚗 Adaptive Vehicles Served",
            f"{adaptive_vehicles:.2f}"
        )


    # ========================================================
    # PERFORMANCE TABLE
    # ========================================================

    st.subheader(
        "📊 Fixed vs Adaptive Signal Performance"
    )


    performance_df = pd.DataFrame({

        "Metric": [

            "Estimated Waiting Time",
            "Vehicles Served"

        ],

        "Fixed Signal": [

            fixed_wait,
            fixed_vehicles

        ],

        "AI Adaptive Signal": [

            adaptive_wait,
            adaptive_vehicles

        ]

    })


    st.dataframe(
        performance_df,
        width="stretch",
        hide_index=True
    )


    # ========================================================
    # AI RECOMMENDATION
    # ========================================================

    st.subheader(
        "🤖 AI Recommendation"
    )


    if waiting_improvement > 0:

        st.success(
            f"""
            🚦 **Adaptive signal control is recommended
            for this simulation scenario.**

            The AI-based adaptive strategy reduced the
            estimated waiting time from **{fixed_wait:.2f}**
            to **{adaptive_wait:.2f}**.

            Estimated waiting-time improvement:
            **{waiting_improvement:.2f}%**

            The system dynamically adjusts signal green
            time according to observed traffic density.
            """
        )


    else:

        st.warning(
            """
            The current simulation does not show an
            improvement over the fixed-time strategy.

            Further calibration of traffic-density
            thresholds and signal timing is recommended.
            """
        )


else:

    st.info(
        """
        📊 Performance evaluation will appear here after
        the traffic video has been processed.
        """
    )


st.divider()


# ============================================================
# 🎥 AI TRAFFIC ANALYSIS VIDEOS
# ============================================================

st.header(
    "🎥 AI Traffic Analysis Videos"
)


video_options = {

    "Vehicle Detection":
        DETECTION_VIDEO,

    "Vehicle Tracking":
        TRACKING_VIDEO,

    "Traffic Density Analysis":
        DENSITY_VIDEO

}


selected_video = st.selectbox(
    "Select processed video",
    list(video_options.keys())
)


selected_path = video_options[
    selected_video
]


if os.path.exists(selected_path):

    st.success(
        f"✅ {selected_video} video available"
    )


    st.video(
        selected_path
    )


else:

    st.warning(
        f"⚠️ {selected_video} video "
        "is not available yet."
    )


st.divider()


# ============================================================
# 📋 SIMULATION DATA
# ============================================================

st.header(
    "📋 Simulation Data"
)


if (
    simulation_df is not None
    and not simulation_df.empty
):

    st.dataframe(
        simulation_df,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Simulation results CSV not found."
    )


st.divider()


# ============================================================
# ⚙️ SYSTEM PIPELINE
# ============================================================

st.header(
    "⚙️ System Pipeline"
)


pipeline = [

    "🎥 Traffic Video Input",

    "🔍 YOLO Vehicle Detection",

    "🚗 Vehicle Tracking",

    "📊 Traffic Density Calculation",

    "🚦 Congestion Classification",

    "🧠 Adaptive Signal Optimization",

    "🖥️ Traffic Signal Simulation",

    "📈 Performance Evaluation"

]


for number, step in enumerate(
    pipeline,
    1
):

    st.write(
        f"**{number}.** {step}"
    )


st.divider()


# ============================================================
# 🛠️ TECHNOLOGY STACK
# ============================================================

st.header(
    "🛠️ Technology Stack"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.info(
        "🐍 Python"
    )


with col2:

    st.info(
        "👁️ OpenCV"
    )


with col3:

    st.info(
        "🤖 YOLO11"
    )


with col4:

    st.info(
        "📊 Streamlit"
    )


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.info(
        "🧠 Deep Learning"
    )


with col2:

    st.info(
        "🚗 Computer Vision"
    )


with col3:

    st.info(
        "🐼 Pandas"
    )


with col4:

    st.info(
        "🚦 Traffic Simulation"
    )


st.divider()


# ============================================================
# 📌 PROJECT SUMMARY
# ============================================================

st.header(
    "📌 Project Summary"
)


st.write(
    """
    The AI-Powered Traffic Flow Optimization System uses
    computer vision and deep learning to analyze traffic
    video data.

    YOLO11 is used to detect vehicles, while traffic
    density analysis estimates the current congestion level.

    Based on the estimated traffic density, the system
    dynamically calculates an appropriate traffic signal
    green time.

    A simulation compares the adaptive signal strategy
    against a fixed-time signal strategy.

    The complete system provides vehicle detection,
    tracking, traffic density analysis, adaptive signal
    optimization, traffic signal simulation, and
    performance evaluation.

    The performance values displayed above are calculated
    directly from the generated simulation results.
    """
)


st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "🚦 AI-Powered Traffic Flow Optimization System "
    "| Major Project"
)