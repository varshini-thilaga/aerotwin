import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  label: string;           // what failed, for the message, e.g. "The 3D view"
  children: ReactNode;
}

interface State {
  failed: boolean;
}

/** Keeps one broken part (for example WebGL not available) from blanking the whole page. */
export default class ErrorBoundary extends Component<Props, State> {
  state: State = { failed: false };

  static getDerivedStateFromError(): State {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`${this.props.label} failed`, error, info.componentStack);
  }

  render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="viewer-fallback" role="alert">
        <p>{this.props.label} could not start. Your browser may have WebGL turned off or unavailable.</p>
        <p className="hint">The other panels below still work.</p>
        <button type="button" onClick={() => this.setState({ failed: false })}>Try again</button>
      </div>
    );
  }
}
