<h2>Hand Finger Counter using MediaPipe</h2>

<p>Real-time hand tracking and finger counting using MediaPipe Tasks and OpenCV.</p>

<h4>Demo</h4>

<p align="center">
  <img src="docs/20260701_110734_cv_detect_hands.gif" width="700" alt="Demo GIF">
</p>

<h4>Features</h4>
<ul>
  <li>Real-time webcam hand detection</li>
  <li>Counts extended fingers using landmark distance comparisons.</li>
  <li>Displays the total number of unfolded fingers.</li>
  <li>Records and saves the annotated webcam output.</li>
</ul>

<h4>How it Works</h4>

<p>The project uses MediaPipe's Hand Landmarker to detect 21 landmarks on each detected hand.</p>

<h4>For each frame:</h4>

<ul>
  <li>Compute the distance from the MCP joint to the fingertip.</li>
  <li>Compute the distance from the MCP joint to the PIP/IP joint.</li>
  <li>If the fingertip is farther from the MCP than the intermediate joint, the finger is considered extended.</li>
</ul>

<h4>Technologies Used</h4>

<ul>
  <li>Python 3</li>
  <li>OpenCV</li>
  <li>MediaPipe Tasks API</li>
</ul>
